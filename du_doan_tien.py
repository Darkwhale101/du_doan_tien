!mkdir -p ~/.kaggle
!cp kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json

!kaggle datasets download -d nguyentrongdai/vietnamese-currency
!unzip vietnamese-currency.zip -d vietnamese-currency-dataset

from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

data_dir = '/content/vietnamese-currency-dataset/dataset'

train_datagen = ImageDataGenerator(
    rescale = 1 / 255.0,
    validation_split = 0.2,
    rotation_range = 20,
    zoom_range = 0.2,
    horizontal_flip = True,
)
train_generator = train_datagen.flow_from_directory(
    data_dir,
    target_size = (128, 128),
    batch_size = 32,
    class_mode = 'categorical',
    subset = 'training'
)
val_generator = train_datagen.flow_from_directory(
    data_dir,
    target_size = (128, 128),
    batch_size = 32,
    class_mode = 'categorical',
    subset = 'validation'
)
print('class:', train_generator.class_indices)

from keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout
from keras.models import Sequential
model=Sequential()
model.add(Conv2D(32, (3,3),activation='relu',input_shape=(128,128,3)))
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Conv2D(64, (3,3),activation='relu'))
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Conv2D(128, (3,3),activation='relu'))
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Flatten())
model.add(Dense(128,activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(13,activation='softmax'))
model.compile(optimizer='adam',loss='categorical_crossentropy',metrics=['accuracy'])

model.fit(train_generator,epochs=5,validation_data=val_generator)
model.save('Vietnamese_currency.keras')


#giao  diện
!pip install gradio

import gradio as gr
from PIL import Image
import numpy as np
from keras.models import load_model
from keras.utils import img_to_array

# -----------------------
# Load model
model = load_model('Vietnamese_currency.keras')

# Mapping chính xác theo class_indices từ model
# Bỏ '.ipynb_checkpoints'
currency_classes = {
    2: "1000",
    3: "10000",
    4: "100000",
    5: "200",
    6: "2000",
    7: "20000",
    8: "200000",
    9: "500",
    10: "5000",
    11: "50000",
    12: "500000"
}

# Thông tin chi tiết từng tờ tiền
currency_info = {
    "1000": ["Mệnh giá: 1.000 VND",
             "Hình Chủ tịch Hồ Chí Minh",
             "Landmark: Văn Miếu - Quốc Tử Giám", 
             "Kích thước: 120x60mm"],
    "2000": ["Mệnh giá: 2.000 VND", 
             "Hình Chủ tịch Hồ Chí Minh", 
             "Landmark: Chùa Một Cột", 
             "Kích thước: 125x65mm"],
    "5000": ["Mệnh giá: 5.000 VND", 
             "Hình Chủ tịch Hồ Chí Minh", 
             "Landmark: Cầu Long Biên", 
             "Kích thước: 130x65mm"],
    "10000": ["Mệnh giá: 10.000 VND", 
              "Hình Chủ tịch Hồ Chí Minh", 
              "Landmark: Đền Ngọc Sơn", 
              "Kích thước: 135x65mm"],
    "20000": ["Mệnh giá: 20.000 VND", 
              "Hình Chủ tịch Hồ Chí Minh", 
              "Landmark: Chùa Trấn Quốc", 
              "Kích thước: 140x70mm"],
    "50000": ["Mệnh giá: 50.000 VND", 
              "Hình Chủ tịch Hồ Chí Minh", 
              "Landmark: Phố cổ Hội An", 
              "Kích thước: 145x70mm"],
    "100000": ["Mệnh giá: 100.000 VND", 
               "Hình Chủ tịch Hồ Chí Minh",
               "Landmark: Văn Miếu - Quốc Tử Giám",
               "Kích thước: 150x70mm"],
    "200000": ["Mệnh giá: 200.000 VND",
               "Hình Chủ tịch Hồ Chí Minh",
               "Landmark: Nhà hát lớn Hà Nội", 
               "Kích thước: 155x70mm"],
    "500000": ["Mệnh giá: 500.000 VND", 
               "Hình Chủ tịch Hồ Chí Minh", 
               "Landmark: Làng Sen, Nghệ An",
               "Kích thước: 160x70mm"],
    "200": ["Mệnh giá: 200 VND", 
            "Hình Chủ tịch Hồ Chí Minh", 
            "Kích thước: 110x50mm"],
    "500": ["Mệnh giá: 500 VND",
            "Hình Chủ tịch Hồ Chí Minh",
            "Kích thước: 115x50mm"]
}
# -----------------------
# Hàm nhận diện và xuất HTML đẹp
def recognize_currency(img):
    img_array = img.resize((128,128))
    img_array = img_to_array(img_array)
    img_array = np.expand_dims(img_array, axis=0)/255.0
    
    # Dự đoán
    prediction_index = np.argmax(model.predict(img_array), axis=-1)[0]
    predicted_currency = currency_classes.get(prediction_index, "Không xác định")
    
    # Thông tin chi tiết
    info_list = currency_info.get(predicted_currency, ["Không có thông tin"])
    
    # Tạo HTML đẹp
    html_content = "<div style='font-family:Arial; font-size:16px; line-height:1.5;'>"
    for line in info_list:
        html_content += f"<p>{line}</p>"
    html_content += "</div>"
    
    return html_content

# -----------------------
# Giao diện Gradio
iface = gr.Interface(
    fn=recognize_currency,
    inputs=gr.Image(type="pil"),
    outputs=gr.HTML(label="Thông tin chi tiết"),
    title="💵 Nhận diện Tiền Việt Nam",
    description="Upload ảnh tiền Việt Nam để nhận diện mệnh giá và xem thông tin chi tiết"
)

iface.launch()
