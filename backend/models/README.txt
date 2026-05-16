═══════════════════════════════════════════════════════
  AgriSense AI — Model Placement Guide
═══════════════════════════════════════════════════════

REQUIRED: Place your trained CNN model here as:
  crop_disease_model.h5

The model MUST have exactly 27 output classes in this
EXACT order (Python sorted — ImageDataGenerator order):

  Index | Class Name
  ------+--------------------------------------------------
   0    | Cotton_Alternaria_Leaf_Spot
   1    | Cotton_Bacterial_Blight
   2    | Cotton_Fusarium_Wilt
   3    | Cotton_Healthy_Leaf
   4    | Cotton_Verticillium_Wilt
   5    | Maize_Blight
   6    | Maize_Common_Rust
   7    | Maize_Gray_Leaf_Spot
   8    | Maize_Healthy
   9    | Rice_Bacterial_leaf_blight
  10    | Rice_Brown_spot
  11    | Rice_Leaf_smut
  12    | Sugarcane_Healthy
  13    | Sugarcane_Mosaic
  14    | Sugarcane_RedRot
  15    | Sugarcane_Rust
  16    | Sugarcane_Yellow
  17    | Tomato__Bacterial_spot
  18    | Tomato__Early_blight
  19    | Tomato__Late_blight        ← NOTE: Late before Leaf (uppercase)
  20    | Tomato__Leaf_Mold
  21    | Tomato__Septoria_leaf_spot
  22    | Tomato__Spider_mites Two-spotted_spider_mite
  23    | Tomato__Target_Spot
  24    | Tomato__Tomato_Yellow_Leaf_Curl_Virus  ← Y before m (uppercase)
  25    | Tomato__Tomato_mosaic_virus
  26    | Tomato__healthy            ← LAST: lowercase h sorts after all uppercase

IMPORTANT NOTES:
  • Windows Explorer shows a different order than Python!
  • Python sorted() puts uppercase letters BEFORE lowercase.
  • So Tomato__Late_blight (L) comes before Tomato__healthy (h).
  • And Tomato__Tomato_Yellow (Y) comes before Tomato__Tomato_mosaic (m).

VERIFY your model's class order by running this in your
training environment BEFORE training:

  from tensorflow.keras.preprocessing.image import ImageDataGenerator
  gen = ImageDataGenerator()
  data = gen.flow_from_directory("path/to/balanced_dataset", batch_size=1)
  print(data.class_indices)
  # Should print: {'Cotton_Alternaria_Leaf_Spot': 0, 'Cotton_Bacterial_Blight': 1, ...}

═══════════════════════════════════════════════════════