import os
import io
import asyncio
import nest_asyncio
from PIL import Image
import torch
import timm
import gradio as gr
from torchvision import transforms
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes

# 1. Modelni yuklash
MODEL_PATH = "food101_fast_best.pth"
dev = "cuda" if torch.cuda.is_available() else "cpu"

# Model klassifikatori
ckpt = torch.load(MODEL_PATH, map_location=dev)
names = [c.replace("_", " ").title() for c in ckpt["classes"]]
net = timm.create_model("mobilenetv3_large_100", pretrained=False, num_classes=len(names))
net.load_state_dict(ckpt["model_state_dict"])
net.to(dev).eval()

tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def predict(image):
    if image is None:
        return None
    with torch.no_grad():
        probs = net(tf(image.convert("RGB")).unsqueeze(0).to(dev)).softmax(1)[0]
    p, i = probs.topk(5)
    return {names[k]: float(v) for v, k in zip(p.tolist(), i.tolist())}

# 2. Telegram Bot sozlamalari
TOKEN = "9222693592:AAG88Tx7j7R4E5XPkkHa7jkQR4O5k7Hnhro"

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Salom! Men taomlarni aniqlovchi botman. Menga biror taom rasmini yuboring va men uni nima ekanligini aytib beraman! 🍽️"
    )

async def handle_image(update: Update, context: ContextTypes.DEFAULT_TYPE):
    status_message = await update.message.reply_text("Rasm tahlil qilinmoqda... 🔄")
    try:
        photo_file = await update.message.photo[-1].get_file()
        img_bytes = await photo_file.download_as_bytearray()
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        preds = predict(image)
        
        if preds:
            response_text = "🍽️ **Model bashorati (Top-5):**\n\n"
            for food, prob in preds.items():
                response_text += f"🔹 **{food}**: {prob*100:.1f}%\n"
            await status_message.edit_text(response_text, parse_mode="Markdown")
        else:
            await status_message.edit_text("Xatolik yuz berdi.")
    except Exception as e:
        await status_message.edit_text(f"Xatolik: {str(e)}")

# 3. Ikkala dasturni parallel yurgizish funksiyasi
async def main():
    nest_asyncio.apply()
    
    # Gradio interfeysini asinxron ishga tushirish
    demo = gr.Interface(
        fn=predict,
        inputs=gr.Image(type="pil", label="Taom rasmini yuklang"),
        outputs=gr.Label(num_top_classes=5, label="Model bashorati (Top-5)"),
        title="🍽️ Taom aniqlovchi",
        description="101 xil taomni aniqlaydigan CNN (MobileNetV3-Large)."
    )
    
    # Gradio'ni alohida thread'da ishga tushiramiz
    loop = asyncio.get_event_loop()
    loop.run_in_executor(None, lambda: demo.launch(share=True, prevent_thread_lock=True))

    # Telegram Botni sozlash
    app = Application.builder().token(TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.PHOTO, handle_image))
    
    print("Telegram bot ishga tushdi...")
    await app.initialize()
    await app.start()
    await app.updater.start_polling()
    
    while True:
        await asyncio.sleep(1)

if __name__ == "__main__":
    asyncio.run(main())