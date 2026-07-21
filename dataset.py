import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

class RubberDRCDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.labels_df = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform
        
        # Keep only numeric DRC values just in case
        self.labels_df['drc'] = pd.to_numeric(self.labels_df['drc'], errors='coerce')
        self.labels_df = self.labels_df.dropna(subset=['drc']).reset_index(drop=True)

    def __len__(self):
        return len(self.labels_df)

    def __getitem__(self, idx):
        img_name = self.labels_df.iloc[idx, 0] # image name
        # The preprocessed images are saved as .png
        base_name = os.path.splitext(img_name)[0]
        png_name = f"{base_name}.png"
        
        img_path = os.path.join(self.img_dir, png_name)
        
        # If png doesn't exist, fallback to jpg
        if not os.path.exists(img_path):
            img_path = os.path.join(self.img_dir, img_name)
            
        image = Image.open(img_path).convert('RGB')
        
        drc_value = float(self.labels_df.iloc[idx, 1])
        
        if self.transform:
            image = self.transform(image)
            
        return image, drc_value
