import torch
from PIL import Image
from transformers import LayoutLMv3Processor, LayoutLMv3ForSequenceClassification, LayoutLMv3Config

# --- 1. SETTINGS & PATHS ---
QUANTIZED_DIR = "./models/best_model_quantized"
# Change this to your actual document image path (use the 'r' for Windows paths)
IMAGE_PATH = r"C:\Users\sumit\OneDrive\Pictures\Screenshots 1\Screenshot 2025-12-02 002541.png" 

def load_quantized_system(save_dir):
    config = LayoutLMv3Config.from_pretrained(save_dir)
    processor = LayoutLMv3Processor.from_pretrained(save_dir)
    
    model = LayoutLMv3ForSequenceClassification(config)

    # FIX: Only quantize the specific layers that support it in LayoutLMv3
    # This avoids quantizing the visual patch embeddings which cause the '.t' error
    # model = torch.quantization.quantize_dynamic(
    #     model, 
    #     {torch.nn.Linear}, 
    #     dtype=torch.qint8
    # )
    
    # CRITICAL: If the error persists, use this more conservative approach:
    # model = torch.quantization.quantize_dynamic(
    #     model, 
    #     {torch.nn.Linear}, 
    #     dtype=torch.qint8,
    #     inplace=False
    # )

    # More surgical quantization
    model = torch.quantization.quantize_dynamic(
        model,
        # Focus only on the classification head and the encoder layers
        {torch.nn.Linear}, 
        dtype=torch.qint8
)

    state_dict = torch.load(f"{save_dir}/quantized_model.bin", map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model, processor

def predict(img_path, model, processor):
    # Load image and ensure it's RGB
    image = Image.open(img_path).convert("RGB")
    
    # Preprocess (OCR + Tokenization + Image Patching)
    # apply_ocr=True uses Tesseract to find text and boxes
    inputs = processor(image, return_tensors="pt", truncation=True)
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Calculate probabilities and get the highest label
    logits = outputs.logits
    probs = torch.softmax(logits, dim=-1)
    prediction_idx = torch.argmax(probs, dim=-1).item()
    
    label = model.config.id2label[prediction_idx]
    confidence = probs[0][prediction_idx].item()
    
    return label, confidence

# --- 2. RUN INFERENCE ---
if __name__ == "__main__":
    try:
        model, processor = load_quantized_system(QUANTIZED_DIR)
        label, score = predict(IMAGE_PATH, model, processor)
        
        print("\n" + "="*30)
        print(f"DOCUMENT TYPE: {label.upper()}")
        print(f"CONFIDENCE:    {score:.2%}")
        print("="*30)
        
    except FileNotFoundError as e:
        print(f"❌ Error: {e}. Check your file paths!")
    except Exception as e:
        print(f"❌ An error occurred: {e}")