# O‘zbekcha PDF Semantik Qidiruv Tizimi

O‘zbek tilidagi PDF kitob va qo‘llanmalar ichidan foydalanuvchi kiritgan so‘z, ibora yoki gapga **ma’no jihatidan (semantik)** eng yaqin matn bo‘laklarini topib, aniq fayl nomi, sahifa raqami, matn parchasi va o‘xshashlik foizi bilan ko‘rsatib beruvchi Django veb-ilovasi.

Tizim to‘liq oflayn va tashqi pullik API kalitlarsiz (`OpenAI`, `Cohere`, `Pinecone` va h.k. siz) ishlaydi.

---

## 1. Ishga tushirish yo‘riqnomasi

### Docker Compose orqali (2 qadamda — tavsiya etiladi)

Talablar: faqat **Docker** va **Docker Compose**. `.env` faylini qo‘lda yaratish shart emas — barcha default qiymatlar `docker-compose.yml` ichida berilgan.

```bash
git clone https://github.com/Farmonbekfarxodov/semantic-search.git
cd semantic-search
docker compose up --build
```

Ilova ishga tushgach, brauzerda quyidagi manzilni oching:
- Asosiy interfeys: `http://localhost:8000`
- Sog‘liqni tekshirish (`health`): `http://localhost:8000/health/`
- JSON qidiruv API (bonus): `http://localhost:8000/api/search/?q=ish+haqi+qanday+hisoblanadi`

### Lokal muhitda ishga tushirish (Docker’siz)

1. PostgreSQL 18 + `pgvector` kengaytmasi o‘rnatilgan bazani ishga tushiring (yoki faqat bazani Docker’da ko‘taring: `docker compose up -d db`).
2. Python 3.14 virtual muhitini yarating va kutubxonalarni o‘rnating:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```
3. Migratsiyalarni qo‘llang va serverni ishga tushiring:
   ```bash
   python manage.py migrate
   python manage.py runserver
   ```

Testlarni ishga tushirish:
```bash
docker compose exec web pytest
```

---

## 2. Tanlangan yondashuv va arxitektura sabablari

| Komponent | Tanlov | Sabab |
|---|---|---|
| **Freymvork** | Django 6.1.x + Gunicorn 27.x | MVT arxitekturasi, xavfsiz fayl yuklash, ORM va PostgreSQL integratsiyasi |
| **Vektor bazasi** | PostgreSQL 18 + `pgvector` (`HnswIndex`) | Hujjat metama’lumotlari va 384 o‘lchamli vektorlar bitta tranzaksion bazada; `CASCADE` o‘chirish atomar ishlaydi |
| **PDF o‘qish** | PyMuPDF (`pymupdf`) | O‘zbekcha lotin/kirill belgilarini tezkor va toza ajratadi, sahifa raqamini 100% aniq beradi |
| **Embedding modeli** | `intfloat/multilingual-e5-small` (384 dim) | Ochiq manbali (~470 MB), API kalitsiz, CPU’da tez ishlaydi va o‘zbekcha matnlarni yaxshi tushunadi |
| **Inference** | CPU-only PyTorch + `sentence-transformers` | GPU’siz Linux serverda ~2.5 GB CUDA kutubxonalarisiz yengil konteyner |

### Asosiy texnik qarorlar:
- **`passage:` va `query:` prefikslari:** E5 oilasidagi modellar asimmetrik qidiruv uchun o‘qitilgan. Hujjat bo‘laklari `passage: <matn>`, qidiruv so‘rovi esa `query: <so'rov>` shaklida kodlanadi va `normalize_embeddings=True` bilan L2-normallashtiriladi.
- **Gunicorn `--workers 1 --threads 4`:** Embedding modeli (~470 MB) singleton sifatida xotiraga faqat 1 marta yuklanadi va barcha HTTP threadlar orasida umumiy ishlatiladi.
- **`ThreadPoolExecutor(max_workers=1)`:** Bir vaqtda bir nechta PDF yuklansa ham ular navbat bilan ketma-ket indekslanadi, natijada CPU va RAM keskin oshib ketmaydi.
- **Sahifa bo‘yicha chunking (`180` so‘z, `35` so‘z overlap):** Bo‘laklar sahifa chegarasidan o‘tmaydi, shuning uchun natijadagi `page_number` doim aniq bo‘ladi. `< 15` so‘zli oxirgi qoldiq esa oldingi bo‘lakka qo‘shiladi.
- **O‘zbekcha matn normallashtirish:** Barcha apostrof variantlari (`’`, `‘`, `ʻ`, `` ` ``, `ʼ`) yagona `'` ga keltiriladi, satr oxiridagi `-\n` bo‘g‘in ko‘chirishlari birlashtiriladi.

---

## 3. O‘xshashlik foizi formulasi

`pgvector` kutubxonasidagi `CosineDistance` funksiyasi ikki L2-normallashtirilgan vektor orasidagi kosinus masofasini qaytaradi:

$$\text{CosineDistance}(A, B) = 1 - \cos(A, B)$$

Bundan kosinus o‘xshashligi va foiz ko‘rinishi quyidagicha hisoblanadi:

$$\text{Cosine Similarity} = 1 - \text{CosineDistance}$$

$$\text{O‘xshashlik (\%)} = \operatorname{round}\bigl(\max(0.0, 1 - \text{distance}) \times 100,\; 1\bigr)$$

> **E5 modellarida o‘xshashlik diapazoni xususiyati:** `intfloat/multilingual-e5-small` modelida kosinus o‘xshashligi odatda `[0.70, 0.92]` oralig‘ida zichlashgan bo‘ladi (hatto bir-biriga aloqasiz matnlar ham 0.65–0.72 atrofida ball olishi mumkin). Shu sababli **78%–88%** oralig‘idagi natijalar amalda juda kuchli semantik yaqinlikni bildiradi.

---

## 4. Real sinovlar

7 ta o‘zbekcha PDF hujjat — jumladan **205 sahifali** O‘zbekiston Respublikasi Mehnat kodeksi (`28.10.2022.pdf`, 617 bo‘lak), **192 sahifali** `Ichindagi ichindadir_@pdf_audio_kitoblar_uz.pdf` (419 bo‘lak) hamda 5 ta sohaga oid qo‘llanma (`mehnat_qonunchiligi.pdf`, `soliq_qollanmasi.pdf`, `axborot_xavfsizligi.pdf`, `tadbirkorlik_kredit.pdf`, `talim_granti_nizomi.pdf`) tizimga yuklanib, indekslash yakunlangach quyidagi so‘rovlar sinab ko‘rildi:

![Yuklangan hujjatlar ro'yxati](docs/screenshots/06_hujjatlar_royxati.png)

| # | Foydalanuvchi so‘rovi | Topilgan 1-o‘rin hujjat | Sahifa | O‘xshashlik | Matnda uchragan asl ibora |
|---|---|---|---|---|---|
| 1 | `ish haqi qanday hisoblanadi` | `mehnat_qonunchiligi.pdf` | 2-sahifa | **83.9%** | *«Maoshni hisoblash tartibi. Xodimga to'lanadigan haq...»* |
| 2 | `xodim necha kun dam olishga haqli` | `mehnat_qonunchiligi.pdf` | 3-sahifa | **79.7%** | *«Dam olish va yillik ta'til. Har bir xodim har yili kamida yigirma bir kalendar kun...»* |
| 3 | `fuqaro daromadidan davlatga qancha tolov qiladi` | `soliq_qollanmasi.pdf` | 1-sahifa | **81.6%** | *«Soliq tizimi asoslari. Davlat byudjetiga majburiy to'lovlar...»* |
| 4 | `kompaniya tizimiga kirish paroli talablari` | `axborot_xavfsizligi.pdf` | 1-sahifa | **84.2%** | *«Parollar va kirish nazorati. Korporativ tizimlarga ulanishda kamida o'n ikki belgidan...»* |
| 5 | `yangi biznes ochish uchun bankdan mablag olish` | `tadbirkorlik_kredit.pdf` | 1-sahifa | **84.3%** | *«Kichik biznesni moliyalashtirish. Oilaviy tadbirkorlik va startap loyihalar...»* |
| 6 | `universitetda yaxshi oqigan talabalarga beriladigan pul` | `talim_granti_nizomi.pdf` | 2-sahifa | **83.1%** | *«Stipendiya va rag'batlantirish. A'lo baholarga o'qiyotgan... maxsus oylik nafaqa...»* |

### Sinov skrinshotlari

**1. «ish haqi qanday hisoblanadi» → «Maoshni hisoblash tartibi» (83.9%)**
![Ish haqi qidiruvi](docs/screenshots/01_ish_haqi.png)

**2. «xodim necha kun dam olishga haqli» → «Dam olish va yillik ta'til» (79.7%)**
![Dam olish qidiruvi](docs/screenshots/02_dam_olish.png)

**3. «fuqaro daromadidan davlatga qancha tolov qiladi» → «Soliq tizimi asoslari» (81.6%)**
![Soliq qidiruvi](docs/screenshots/03_soliq.png)

**4. «kompaniya tizimiga kirish paroli talablari» → «Parollar va kirish nazorati» (84.2%)**
![Parol va xavfsizlik qidiruvi](docs/screenshots/04_parol_xavfsizlik.png)

**5. «yangi biznes ochish uchun bankdan mablag olish» → «Kichik biznesni moliyalashtirish» (84.3%)**
![Biznes kredit qidiruvi](docs/screenshots/05_biznes_kredit.png)

### Katta hajmli (205 sahifali) hujjat bo‘yicha filtrlash va qidiruv sinovi

617 ta bo‘lakka ajratilgan `28.10.2022.pdf` hujjati tanlanganda, `Kodeksning` so‘rovi bo‘yicha tizim hujjatning kirish va asosiy qoidalaridan eng yaqin bo‘laklarni (1-sahifa — **84.8%**, 9-sahifa — **84.8%**) tezkor topib berdi:

![205 sahifali hujjatda qidiruv — 1-natija (1-sahifa, 84.8%)](docs/screenshots/07_katta_pdf_kodeks_1.png)
![205 sahifali hujjatda qidiruv — 2-natija (9-sahifa, 84.8%)](docs/screenshots/08_katta_pdf_kodeks_2.png)

---

## 5. Cheklovlar va yaxshilash yo‘llari

1. **Skaner qilingan PDF’lar (rasm ko‘rinishidagi hujjatlar):** Hozirgi versiyada faqat matn qatlamiga ega PDF’lar o‘qiladi (`< 20` belgi bo‘lsa `FAILED` holatiga o‘tadi). Kelajakda **Tesseract OCR** (`uzb` + `uzb_cyrl`) yoki **PaddleOCR** qo‘shish orqali skaner hujjatlarni ham qo‘llab-quvvatlash mumkin.
2. **Murakkab jadvallar va ko‘p ustunli maket:** Oddiy `get_text("text")` jadvallardagi ustunlarni ketma-ket qo‘shib yuborishi mumkin. `PyMuPDF4LLM` yoki layout-aware parser joriy etish kontekst sifatini oshiradi.
3. **Lotin ↔ Kirill aralash qidiruv:** Foydalanuvchi lotin alifbosida so‘rov berib, kirillcha hujjatdan (yoki aksincha) qidirganda aniqlik pasayishi mumkin. So‘rov va matnni indekslashdan oldin transliteratsiya qilish bu muammoni hal qiladi.
4. **Aniq terminlar va modda raqamlari (amaliy kuzatuv):** Sof semantik qidiruv «124-modda» yoki «166-modda» kabi aniq raqamli so‘rovlarda leksik qidiruvdan orqada qolishi mumkin. Masalan, 205 sahifali `28.10.2022.pdf` hujjatidan *«Kodeksning 166-moddasida nazarda»* deb qidirilganda, tizim aynan `166-modda`ni emas, balki mehnat shartnomasini bekor qilishga oid mazmunan yaqin `168-`, `161-` va `143-moddalar`ni (51-, 65- va 101-sahifalar, **85.0%–84.8%** o‘xshashlik bilan) yuqoriga chiqardi. PostgreSQL Full-Text Search (BM25) + `pgvector` natijalarini **RRF (Reciprocal Rank Fusion)** bilan birlashtirish (*Hybrid Search*) aniq raqamlar va terminlar bo‘yicha aniqlikni keskin oshiradi.

   ![Aniq modda raqami qidiruvidagi semantik cheklov — 51-sahifa (85.0%)](docs/screenshots/09_modda_cheklovi_1.png)
   ![Aniq modda raqami qidiruvidagi semantik cheklov — 65 va 101-sahifalar (84.8%)](docs/screenshots/10_modda_cheklovi_2.png)

5. **Reranking bosqichi:** Dastlabki top-30 nomzodni `BAAI/bge-reranker-v2-m3` kabi cross-encoder reranker orqali qayta saralab top-10 ni chiqarish qidiruv sifatini yanada yaxshilaydi.
