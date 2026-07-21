import os
import glob
from pathlib import Path
from PIL import Image
from rembg import remove, new_session

def process_images(input_dir, output_dir, test_mode=False, model_name="u2net"):
    os.makedirs(output_dir, exist_ok=True)
    print(f"Loading {model_name} model...")
    session = new_session(model_name)
    
    image_paths = [
    str(p) for p in Path(input_dir).iterdir()
    if p.suffix.lower() == ".jpg"
    ]
    print(f"Found {len(image_paths)} images to process.")
    
    if test_mode and len(image_paths) > 0:
        print("Test mode enabled. Only processing the first image.")
        image_paths = [image_paths[0]]
        
    for img_path in image_paths:
        filename = os.path.basename(img_path)

        name_without_ext = os.path.splitext(filename)[0]
        out_filename = f"{name_without_ext}.png"
        out_path = os.path.join(output_dir, out_filename)
        
        print(f"Processing: {filename} -> {out_filename}")
        
        try:
            with open(img_path, "rb") as i:
                input_data = i.read()
                
            output_data = remove(input_data, session=session)
            
            with open(out_path, "wb") as o:
                o.write(output_data)
                
            print(f"Successfully saved {out_filename}")
            
        except Exception as e:
            print(f"Error processing {filename}: {e}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Preprocess rubber dataset by removing background")
    parser.add_argument("--input", default=r"e:\Internship\Model building\split_dataset\train\images", help="Input directory")
    parser.add_argument("--output", default=r"e:\Internship\Model building\split_dataset\train\images_preprocessed", help="Output directory")
    parser.add_argument("--test", action="store_true", help="Run in test mode (only 1 image)")
    parser.add_argument("--model", choices=["u2net", "birefnet-general"], help="Model to use for background removal (if omitted, you will be prompted)")
    
    args = parser.parse_args()
    
    model_name = args.model
    if not model_name:
        print("Please select the model to use for background removal:")
        print("1) U2-Net (Standard)")
        print("2) BiRefNet-General (High Accuracy)")
        choice = input("Enter 1 or 2 [default: 1]: ").strip()
        model_name = "birefnet-general" if choice == "2" else "u2net"
        
    print(f"Selected model: {model_name}")
    
    process_images(args.input, args.output, args.test, model_name=model_name)
