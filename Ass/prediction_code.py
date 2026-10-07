# This code is designed to be run within your ML.ipynb notebook
# after the model has been trained and variables like 'model', 'device', 
# 'validation_transforms', 'base_directory', 'batch_size', 'train_dataset' are defined.

import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

class TestDataset(Dataset):
    def __init__(self, directory, transform=None):
        self.directory = directory
        self.transform = transform
        # Load all image files (jpg, jpeg, png)
        self.image_files = sorted([f for f in os.listdir(directory) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        file_name = self.image_files[idx]
        img_path = os.path.join(self.directory, file_name)
        # Ensure image is loaded in RGB to match training
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        # Return image and filename (filename is needed for submission)
        return image, file_name

# 1. Define Test Data Loading
# We use the same 'validation_transforms' as used during evaluation
test_directory = os.path.join(base_directory, "test")
print(f"Loading test images from: {test_directory}")

test_dataset = TestDataset(test_directory, transform=validation_transforms)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

print(f"Found {len(test_dataset)} test images.")

# 2. Prediction Loop
print("\n--- Generating Predictions ---")
model.eval() # Set model to evaluation mode
predictions = []
file_names = []

with torch.no_grad():
    for inputs, filenames in test_loader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        # Get the class index with the highest probability
        _, preds = torch.max(outputs, 1)
        
        predictions.extend(preds.cpu().numpy())
        file_names.extend(filenames)

# 3. Map Predictions to Class Labels
# train_dataset.classes maps indices (0, 1, 2...) back to folder names (original labels)
print("Mapping predictions to class labels...")
predicted_labels = [train_dataset.classes[idx] for idx in predictions]

# 4. Save Submission
submission_df = pd.DataFrame({
    'file_name': file_names,
    'id': predicted_labels
})

submission_file = 'submission.csv'
submission_df.to_csv(submission_file, index=False)
print(f"Submission saved to {submission_file}")
print("First 5 predictions:")
print(submission_df.head())
