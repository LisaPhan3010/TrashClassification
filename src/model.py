import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

from data import IMG_HEIGHT, IMG_WIDTH

INPUT_SHAPE = (IMG_HEIGHT, IMG_WIDTH, 3)
EPOCHS = 20
MODEL_PATH = 'best_model.h5'

def build_model(num_classes: int):
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=INPUT_SHAPE,
        include_top=False,
        weights='imagenet'
    )

    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model = tf.keras.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model

def train_model(model, train_generator, val_generator):
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        ModelCheckpoint('best_model.h5', save_best_only=True, monitor='val_loss')
    ]

    hist = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    return hist

def plot_curve(hist):
    #Accuracy
    plt.figure()
    plt.plot(hist.history['accuracy'], label='Train accuracy')
    plt.plot(hist.history['val_accuracy'], label='Val Accuracy')
    plt.legend()
    plt.title("Accuracy")
    plt.show()
    
    # Loss
    plt.figure()
    plt.plot(hist.history['loss'], label='Train Loss:')
    plt.plot(hist.history['val_loss'], label='Val Loss:')
    plt.legend()
    plt.title("Loss")
    plt.show()

def evaluate_model(model, val_generator, classnames):
    val_predict = model.predict(val_generator)
    y_pred = np.argmax(val_predict, axis=1)
    y_true = val_generator.classes

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=classnames))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.colorbar()
    
    tick_marks = np.arange(len(classnames))
    plt.xticks(tick_marks, classnames, rotation=45)
    plt.yticks(tick_marks, classnames)
    
    for i in range(len(classnames)):
        for j in range(len(classnames)):
            plt.text(j, i, cm[i, j], ha='center', va='center')
    
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.show()

    