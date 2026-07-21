import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split

# Paths
base_dir = r"e:\Internship\Model building\Dataset"
csv_path = os.path.join(base_dir, "values", "labels.csv")
images_dir = os.path.join(base_dir, "images")
output_dir = r"e:\Internship\Model building\split_dataset"

# Load labels
df = pd.read_csv(csv_path)

# Filter out rows with non-numeric DRC values and missing images
df['drc_numeric'] = pd.to_numeric(df['drc'], errors='coerce')
valid_df = df[df['drc_numeric'].notna()].copy()

# Ensure we only keep images that exist
existing_images = set(os.listdir(images_dir))
valid_df['exists'] = valid_df['image'].apply(lambda img: str(img).strip() in existing_images)
valid_df = valid_df[valid_df['exists']].copy()

# Drop the temporary columns, we just need 'image' and 'drc_numeric' for clean labels
final_df = valid_df[['image', 'drc_numeric']].rename(columns={'drc_numeric': 'drc'})

print(f"Total valid images available for split: {len(final_df)}")

# Create splits
# We want: Train (133), Val (29), Test (29) -> 133/191 = 0.696, 29/191 = 0.1518
# Instead of percentages, we can use exact numbers or simply train_test_split twice.
train_df, temp_df = train_test_split(final_df, train_size=133, random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=29, random_state=42)

print(f"Split completed: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")

def setup_split(split_name, split_df):
    split_images_dir = os.path.join(output_dir, split_name, "images")
    os.makedirs(split_images_dir, exist_ok=True)
    
    # Save corresponding CSV
    csv_out_path = os.path.join(output_dir, split_name, "labels.csv")
    split_df.to_csv(csv_out_path, index=False)
    
    # Copy images
    for _, row in split_df.iterrows():
        img_name = str(row['image']).strip()
        src_path = os.path.join(images_dir, img_name)
        dst_path = os.path.join(split_images_dir, img_name)
        if not os.path.exists(dst_path):
            shutil.copy2(src_path, dst_path)
            
    print(f"Setup {split_name} split with {len(split_df)} images.")

# Execute setup
setup_split("train", train_df)
setup_split("val", val_df)
setup_split("test", test_df)

print("Dataset splitting and file copying completed successfully!")
