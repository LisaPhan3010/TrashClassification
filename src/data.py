from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_HEIGHT = 128
IMG_WIDTH  = 128
BATCH_SIZE = 32

def get_data(data_dir: str):
    train_data = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.1,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1
    )

    val_data = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.1
    )

    train_generator = train_data.flow_from_directory(
        directory=data_dir,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        shuffle=True
    )

    val_generator = val_data.flow_from_directory(
        directory=data_dir,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )

    return train_generator, val_generator
