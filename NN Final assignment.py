#!/usr/bin/env python
# coding: utf-8

# In[1]:


import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
# Load the pre-trained MobileNetV2 model, excluding the top classification layer
base_model = MobileNetV2(input_shape=(96, 96, 3), include_top=False, weights='imagenet')
# Freeze the base model
base_model.trainable = False


# In[2]:


from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, GlobalAveragePooling2D, Dense
# Create new model on top
inputs = Input(shape=(96, 96, 3))
x = base_model(inputs)
x = GlobalAveragePooling2D()(x)
outputs = Dense(10, activation='softmax')(x)
model = Model(inputs, outputs)


# In[3]:


from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical
# Load CIFAR-10 data
(train_images, train_labels), (test_images, test_labels) = cifar10.load_data()
# Normalize pixel values to be between 0 and 1
train_images, test_images = train_images / 255.0, test_images / 255.0
# Convert labels to one-hot encoding
train_labels = to_categorical(train_labels, 10)
test_labels = to_categorical(test_labels, 10)
# Resize images from 32x32 to 96x96 to fit MobileNetV2 input size requirements
train_images_resized = tf.image.resize(train_images, (96, 96))
test_images_resized = tf.image.resize(test_images, (96, 96))


# In[5]:


from tensorflow.keras.optimizers import Adam
# Compile the model
model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy',
metrics=['accuracy'])
# Train the model
model.fit(
train_images_resized, train_labels,
epochs=5,
batch_size = 128,
validation_split=0.3,
)
# Evaluate the model
model.evaluate(test_images_resized, test_labels)


# In[1]:


import matplotlib.pyplot as plt
import numpy as np
plt.hist(np.random.normal(size=100000), bins=100)
plt.show()


# In[ ]:


import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.datasets import cifar10

# Load CIFAR-10 dataset
(x_train, y_train), (x_val, y_val) = cifar10.load_data()
x_train, x_val = x_train / 255.0, x_val / 255.0

# Define your CNN model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(10)
])

# Compile the model
model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

# Train the model
history = model.fit(x_train, y_train, epochs=10, validation_data=(x_val, y_val))

# Plot the training and validation loss
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

# Plot the training and validation accuracy
plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

plt.show()



# In[11]:


import matplotlib.pyplot as plt
history = model.fit(x_train, y_train, epochs=10, validation_data=(x_val, y_val))
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(10),
])

# Compile the model
model.compile(optimizer='adam',loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('model accuracy')
plt.ylabel('accuracy')
plt.xlabel('epoch')
plt.legend(['train', 'test'], loc='upper left')
plt.show()


# In[4]:


import tensorflow as tf
from tensorflow.keras import optimizers
from keras.models import Sequential
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
model.compile(optimizer=tf.keras.optimizers.Adam(), loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),metrics=['accuracy'])

(x_train, y_train), (x_val, y_val) = cifar10.load_data()
x_train, x_val = x_train / 255.0, x_val / 255.0
model.compile(optimizer=tf.keras.optimizers.Adam(),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(10),

history = model.fit(x_train, y_train, epochs=10, validation_data=(x_val, y_val))
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('model loss')
plt.ylabel('loss')
plt.xlabel('epoch')
plt.legend(['train', 'test'],
loc='upper left')
plt.show()


# In[29]:


import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.optimizers import SGD, Adam, RMSprop
from tensorflow.keras.callbacks import TensorBoard
from sklearn.model_selection import ParameterGrid
from datetime import datetime

# Define your neural network architecture
def create_model(learning_rate, batch_size):
    model = Sequential([
        Flatten(input_shape=(28, 28)),  # Adjust input shape based on your data
        Dense(128, activation='relu'),
        Dense(10, activation='softmax')  # Assuming a classification task with 10 classes
    ])
    
    # Compile the model with the specified optimizer and learning rate
    optimizer = SGD(learning_rate=learning_rate)
    model.compile(optimizer=optimizer,
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    
    return model

# Define the grid of hyperparameter values
param_grid = {
    'learning_rate': [0.001, 0.01, 0.1],
    'batch_size': [32, 64, 128]
}

# Create a list of hyperparameter combinations
hyperparameter_combinations = list(ParameterGrid(param_grid))

# Load your dataset (replace this with your actual data loading code)
(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.fashion_mnist.load_data()

# Normalize pixel values to be between 0 and 1
train_images, test_images = train_images / 255.0, test_images / 255.0

# Create a directory for TensorBoard logs
log_dir = "logs/grid_search/" + datetime.now().strftime("%Y%m%d-%H%M%S")
tensorboard_callback = TensorBoard(log_dir=log_dir, histogram_freq=1)

# Perform grid search optimization
for hyperparams in hyperparameter_combinations:
    print(f"Training model with hyperparameters: {hyperparams}")
    
    # Create and compile the model with current hyperparameters
    model = create_model(learning_rate=hyperparams['learning_rate'], batch_size=hyperparams['batch_size'])
    
    # Train the model
    model.fit(train_images, train_labels, epochs=5, batch_size=hyperparams['batch_size'],
              validation_data=(test_images, test_labels), callbacks=[tensorboard_callback])

# To launch TensorBoard, run this command in the terminal from the directory where your notebook/script is located:
# tensorboard --logdir logs/grid_search/


# In[5]:


import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.optimizers import SGD, Adam, RMSprop
from tensorflow.keras.callbacks import TensorBoard
from sklearn.model_selection import ParameterSampler
from datetime import datetime
import numpy as np

# Define your neural network architecture
def create_model(learning_rate, batch_size, num_neurons):
    model = Sequential([
        Flatten(input_shape=(28, 28)),  # Adjust input shape based on your data
        Dense(num_neurons, activation='relu'),
        Dense(10, activation='softmax')  # Assuming a classification task with 10 classes
    ])
    
    # Compile the model with the specified optimizer and learning rate
    optimizer = SGD(learning_rate=learning_rate)
    model.compile(optimizer=optimizer,
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    
    return model

# Define the hyperparameter space for random search
param_space = {
    'learning_rate': [0.001, 0.01, 0.1],
    'batch_size': [32, 64, 128],
    'num_neurons': [64, 128, 256]
}

# Set the number of random samples
num_samples = 10

# Perform random search optimization
param_samples = list(ParameterSampler(param_space, n_iter=num_samples, random_state=42))

# Load your dataset (replace this with your actual data loading code)
(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.fashion_mnist.load_data()

# Normalize pixel values to be between 0 and 1
train_images, test_images = train_images / 255.0, test_images / 255.0

# Create a directory for TensorBoard logs
log_dir = "logs/random_search/" + datetime.now().strftime("%Y%m%d-%H%M%S")
tensorboard_callback = TensorBoard(log_dir=log_dir, histogram_freq=1)

# Perform random search optimization
for hyperparams in param_samples:
    print(f"Training model with hyperparameters: {hyperparams}")
    
    # Create and compile the model with current hyperparameters
    model = create_model(learning_rate=hyperparams['learning_rate'],
                         batch_size=hyperparams['batch_size'],
                         num_neurons=hyperparams['num_neurons'])
    
    # Train the model
    model.fit(train_images, train_labels, epochs=5, batch_size=hyperparams['batch_size'],
              validation_data=(test_images, test_labels), callbacks=[tensorboard_callback])

# To launch TensorBoard, run this command in the terminal from the directory where your notebook/script is located:
# tensorboard --logdir logs/random_search/


# In[5]:


import numpy as np

# Define the hyperparameter search space
param_space = {
    'learning_rate': np.logspace(-4, -1, 4),  # Example values for learning rate
    'dropout_rate': np.linspace(0.1, 0.5, 5),   # Example values for dropout rate
    'batch_size': [16, 32, 64, 128]  # Example values for batch size
}

# Randomly sample combinations
num_combinations = 10  # Choose the number of random combinations
random_combinations = []

for _ in range(num_combinations):
    random_combination = {param: np.random.choice(values) for param, values in param_space.items()}
    random_combinations.append(random_combination)

print(random_combinations)


# In[6]:


import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.callbacks import TensorBoard

# Load CIFAR-10 dataset
(x_train, y_train), (x_val, y_val) = cifar10.load_data()
x_train, x_val = x_train / 255.0, x_val / 255.0

def build_model(learning_rate, dropout_rate, batch_size):
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(dropout_rate),
        Dense(10)
    ])

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=['accuracy'])

    return model

# Random Sampling
param_space = {
    'learning_rate': np.logspace(-4, -1, 4),
    'dropout_rate': np.linspace(0.1, 0.5, 5),
    'batch_size': [16, 32, 64, 128]
}

num_combinations = 10
random_combinations = []

for _ in range(num_combinations):
    random_combination = {param: np.random.choice(values) for param, values in param_space.items()}
    random_combinations.append(random_combination)

# Model Training
for i, params in enumerate(random_combinations):
    model = build_model(params['learning_rate'], params['dropout_rate'], params['batch_size'])
    tensorboard_callback = TensorBoard(log_dir=f"logs/random_search/{i}")
    history = model.fit(x_train, y_train, epochs=10, validation_data=(x_val, y_val),
                        batch_size=params['batch_size'], callbacks=[tensorboard_callback])
    from keras.layers import Dropout
def build_model(learning_rate, dropout_rate, batch_size):
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(dropout_rate),
        Dense(10)
    ])

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=['accuracy'])

    return model

from tensorflow.keras.callbacks import TensorBoard

# Loop through random combinations and train the model
for i, params in enumerate(random_combinations):
    model = build_model(**params)  # Assume you have a function build_model that constructs the model with given hyperparameters
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=params['learning_rate']),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=['accuracy'])

    tensorboard_callback = TensorBoard(log_dir=f"logs/random_search/{i}")

    history = model.fit(x_train, y_train, epochs=10, validation_data=(x_val, y_val),
                        batch_size=params['batch_size'], callbacks=[tensorboard_callback])

# Now, you can visualize the TensorBoard logs in your terminal using the following command:
# tensorboard --logdir logs/random_search/ 

