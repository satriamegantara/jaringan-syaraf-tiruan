"""Train script for water meter digit classifier.

Usage example:
python src/train.py --data_dir data/processed/digits --epochs 10 --batch_size 32
"""
import argparse
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt


def build_simple_cnn(input_shape=(64,64,3), num_classes=10):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Rescaling(1./255),
        layers.Conv2D(32, 3, activation='relu', padding='same'),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation='relu', padding='same'),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation='relu', padding='same'),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


def plot_history(history, out_path=None):
    plt.figure(figsize=(8,4))
    plt.subplot(1,2,1)
    plt.plot(history.history['loss'], label='loss')
    plt.plot(history.history['val_loss'], label='val_loss')
    plt.legend()
    plt.title('Loss')

    plt.subplot(1,2,2)
    plt.plot(history.history['accuracy'], label='acc')
    plt.plot(history.history['val_accuracy'], label='val_acc')
    plt.legend()
    plt.title('Accuracy')

    if out_path:
        plt.savefig(out_path)
    plt.show()


def main(args):
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise SystemExit(f"Data directory {data_dir} does not exist. Prepare processed digit folders first.")

    print('Loading datasets from', data_dir)
    train_ds = tf.keras.utils.image_dataset_from_directory(
        str(data_dir),
        labels='inferred',
        label_mode='int',
        batch_size=args.batch_size,
        image_size=(64,64),
        validation_split=0.2,
        subset='training',
        seed=123
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        str(data_dir),
        labels='inferred',
        label_mode='int',
        batch_size=args.batch_size,
        image_size=(64,64),
        validation_split=0.2,
        subset='validation',
        seed=123
    )

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(AUTOTUNE)
    val_ds = val_ds.prefetch(AUTOTUNE)

    num_classes = len(train_ds.class_names)
    print('Detected classes:', train_ds.class_names)

    model = build_simple_cnn(input_shape=(64,64,3), num_classes=num_classes)
    model.summary()

    checkpoint = ModelCheckpoint(args.checkpoint, save_best_only=True, monitor='val_accuracy', mode='max')
    early = EarlyStopping(patience=8, restore_best_weights=True, monitor='val_loss')
    reduce_lr = ReduceLROnPlateau(patience=4, factor=0.5)

    history = model.fit(
        train_ds,
        epochs=args.epochs,
        validation_data=val_ds,
        callbacks=[checkpoint, early, reduce_lr]
    )

    plot_history(history, out_path=args.plot)

    # Save final model
    model.save(args.final_model)
    print('Saved final model to', args.final_model)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='data/processed/digits', help='Processed digit directory (class subfolders)')
    parser.add_argument('--checkpoint', type=str, default='models/best.h5')
    parser.add_argument('--final_model', type=str, default='models/final.h5')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--plot', type=str, default='results/training.png')
    args = parser.parse_args()
    main(args)
