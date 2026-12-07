# 🍽️ Food-101 Image Classifier (Gradio & Telegram Bot)

Ushbu loyiha 101 xil taom turini aniqlay oladigan chuqur o'qitish modeliga asoslangan. Model sifatida **MobileNetV3-Large** arxitekturasidan foydalanilgan va u PyTorch orqali realizatsiya qilingan.

Loyiha bir vaqtning o'zida ham **Gradio** veb-interfeysini va ham **Telegram Bot**ni ishga tushira oladi.

## ✨ Xususiyatlari
* **Top-5** ehtimollik darajasi bilan taomlarni aniqlash.
* Foydalanuvchi do'stona Gradio veb interfeysi.
* Rasmlarni qabul qilib, ularni tahlil qiluvchi Telegram bot.

## 🚀 Ishga tushirish yo'riqnomasi

### 1. Reaktiv muhitni o'rnatish
Avval loyihani kompyuteringizga klonlang:
```bash
git clone <github_repo_link>
cd <folder_name>
```

Kerakli kutubxonalarni o'rnating:
```bash
pip install -r requirements.txt
```

### 2. Model og'irliklarini joylashtirish
`food101_fast_best.pth` faylini loyihaning asosiy papkasiga yuklang.

### 3. Dasturni ishga tushirish
Loyihani ishga tushirish uchun quyidagi buyruqni bering:
```bash
python app.py
```

Ishga tushgandan so'ng Gradio sizga lokal va umumiy (public share) havolalarni beradi, Telegram bot esa faol holatga o'tadi.