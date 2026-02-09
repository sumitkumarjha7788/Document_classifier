import torch
import os
from transformers import LayoutLMv3ForSequenceClassification, LayoutLMv3Processor

def create_quantized_model(model_dir, save_dir):
    print(f"--- Quantizing Model from {model_dir} ---")
    
    # 1. Check for the model file (could be .bin or .safetensors)
    bin_path = os.path.join(model_dir, "pytorch_model.bin")
    safe_path = os.path.join(model_dir, "model.safetensors")
    
    if os.path.exists(safe_path):
        actual_model_file = safe_path
    elif os.path.exists(bin_path):
        actual_model_file = bin_path
    else:
        raise FileNotFoundError(f"Could not find model weights in {model_dir}. "
                                "Ensure you ran trainer.save_model() first.")

    # 2. Load the fine-tuned model
    model = LayoutLMv3ForSequenceClassification.from_pretrained(model_dir)
    processor = LayoutLMv3Processor.from_pretrained(model_dir)
    
    # 3. Apply Dynamic Quantization
    quantized_model = torch.quantization.quantize_dynamic(
        model, 
        {torch.nn.Linear}, 
        dtype=torch.qint8
    )

    # 4. Create the save directory and save everything
    os.makedirs(save_dir, exist_ok=True)
    
    # We save as a .bin for the quantized version as it's a custom PyTorch object
    quantized_bin_path = os.path.join(save_dir, "quantized_model.bin")
    torch.save(quantized_model.state_dict(), quantized_bin_path)
    
    model.config.save_pretrained(save_dir)
    processor.save_pretrained(save_dir)

    # 5. Size Comparison
    orig_size = os.path.getsize(actual_model_file) / (1024 * 1024)
    quant_size = os.path.getsize(quantized_bin_path) / (1024 * 1024)
    
    print(f"✅ Quantization Complete!")
    print(f"Detected File:  {os.path.basename(actual_model_file)}")
    print(f"Original Size:  {orig_size:.2f} MB")
    print(f"Quantized Size: {quant_size:.2f} MB ({((orig_size-quant_size)/orig_size)*100:.1f}% reduction)")

if __name__ == "__main__":
    # Ensure the path matches where your trainer saved the best model
    create_quantized_model("models/best_model", "models/best_model_quantized")