"""---------------------------------
Load train-test-val data sets
------------------------------------"""

BATCH_SIZE = 64
IMAGE_SIZE = (168, 224)
CLASSES = ['Drought_Trial001_2', 'Watered_Trial001_1']

train_ds = keras.utils.image_dataset_from_directory(
    DATA_ROOT / "train",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=CLASSES,
    shuffle=True,
    seed=SEED_SIZE
)

validation_ds = keras.utils.image_dataset_from_directory(
    DATA_ROOT / "validation",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=CLASSES,
    shuffle=False,

)

test_ds = keras.utils.image_dataset_from_directory(
    DATA_ROOT / "test",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=CLASSES,
    shuffle=False
)

# Check classes
classes = train_ds.class_names
print(f'Classes: {classes}')

# train_labels = []
# for _, labels in train_ds:
#     train_labels.extend(labels.numpy().flatten())

# train_labels = np.array(train_labels)
# print("Total training samples:", len(train_labels))
# print("Class 0 count:", np.sum(train_labels == 0))
# print("Class 1 count:", np.sum(train_labels == 1))

"""---------------------------------
TensorFlow Autotune
------------------------------------"""

# Performance optimization using tf.data, maximizing GPU/TPU utilization
AUTOTUNE = tf.data.AUTOTUNE

validation_ds = validation_ds.map(lambda x, y: (x / 255.0, y), num_parallel_calls=AUTOTUNE)
train_ds = train_ds.map(lambda x, y: (x / 255.0, y), num_parallel_calls=AUTOTUNE)
test_ds = test_ds.map(lambda x, y: (x / 255.0, y), num_parallel_calls=AUTOTUNE)

train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
validation_ds = validation_ds.cache().prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)

"""---------------------------------
Model 1 - CNN
------------------------------------"""

# Construct model
FILTER_1 = 32
FILTER_2 = 64
FILTER_3 = 128
KERNEL_SIZE = (3,3)

CNN_model = Sequential([
    # Rescaling(1./255, name='normalization', input_shape=(168, 224, 3)),
    RandomFlip("horizontal"),
    RandomZoom(height_factor=(-0.2, 0.2), width_factor=(-0.2, 0.2)),
    RandomRotation(0.1),
    RandomContrast(0.2),

    Conv2D(FILTER_1, KERNEL_SIZE, padding = 'same'),
    BatchNormalization(),
    Activation('relu'),
    MaxPooling2D(2, 2),
    

    Conv2D(FILTER_2, KERNEL_SIZE, padding = 'same'),
    BatchNormalization(),
    Activation('relu'),
    MaxPooling2D(2, 2),

    Conv2D(FILTER_3, KERNEL_SIZE, padding = 'same'),
    BatchNormalization(),
    Activation('relu'),
    MaxPooling2D(2, 2),
    
    Flatten(),
    Dense(64, activation='relu', kernel_regularizer=regularizers.l2(1e-4)),
    # GlobalAveragePooling2D(),
    # Dense(128, activation='relu'),
    Dropout(0.4),
    Dense(1, activation='sigmoid', dtype='float32', kernel_regularizer=regularizers.l2(1e-4), kernel_initializer='he_normal') #kernel_initializer='he_normal', glorot_uniform

], name='CNN_classifier')

"""---------------------------------
Model Fitting
------------------------------------"""

#lr_schedule = optimizers.schedules.CosineDecayRestarts(
    #initial_learning_rate=1e-3,
    #first_decay_steps=1000
#)

CNN_model.compile(
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss = tf.keras.losses.BinaryCrossentropy(label_smoothing=0.1),
    metrics = ['accuracy']
)

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss', 
    patience=5,          
    restore_best_weights=True
)


CNN_history = CNN_model.fit(train_ds,
              validation_data = validation_ds,
              epochs = 10,
              callbacks=[early_stopping])

print(CNN_history.history)
