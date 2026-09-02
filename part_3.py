from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.ensemble import RandomForestClassifier
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import time

# GPU setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Download the data, if not already on disk and load it as numpy arrays
lfw_people = fetch_lfw_people(min_faces_per_person=70, resize=0.4)

# Extract the meaningful parameters of the faces dataset
# introspect the images arrays to find the shapes (for plotting)
n_samples, h, w = lfw_people.images.shape

target_names = lfw_people.target_names
n_classes = target_names.shape[0]

print("Total dataset size:")
print("n_samples: %d" % n_samples)
#print("n_features: %d" % n_features)
print("n_classes: %d" % n_classes)

# GPU-accelerated PCA implementation using PyTorch
n_components = 150

#--------------Processing data-----------------
# The following code could be used for data preprocessing if using pytorch
X = lfw_people.images
Y = lfw_people.target
# Verify the value range of X_train. No normalization is necessary in this case,
# as the input values already fall within the range of 0.0 to 1.0.
print("X_min:",X.min(),"X_train_max:", X.max())
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.25, random_state=42)
X_train = X_train[:, np.newaxis, :, :]
X_test = X_test[:, np.newaxis, :, :]
print("X_train shape:", X_train.shape)


def gpu_pca(X_train, X_test, n_components):
    """
    Perform PCA using PyTorch with GPU acceleration
    """
    print("Starting GPU-accelerated PCA...")
    start_time = time.time()

    # Convert to PyTorch tensors and move to GPU
    X_train_tensor = torch.from_numpy(X_train).float().to(device)
    X_test_tensor = torch.from_numpy(X_test).float().to(device)

    # Center the data (compute mean on GPU)
    mean = torch.mean(X_train_tensor, dim=0, keepdim=True)
    X_train_centered = X_train_tensor - mean
    X_test_centered = X_test_tensor - mean

    # Perform SVD on GPU
    print("Performing SVD on GPU...")
    U, S, V = torch.linalg.svd(X_train_centered, full_matrices=False)

    # Select top n_components
    components = V[:n_components]  # Shape: (n_components, n_features)

    # Project data into PCA subspace using GPU matrix multiplication
    X_train_transformed = torch.matmul(X_train_centered, components.T)
    X_test_transformed = torch.matmul(X_test_centered, components.T)

    # Convert back to numpy for compatibility with sklearn
    X_train_pca = X_train_transformed.cpu().numpy()
    X_test_pca = X_test_transformed.cpu().numpy()
    components_np = components.cpu().numpy()
    S_np = S.cpu().numpy()
    mean_np = mean.cpu().numpy()

    end_time = time.time()
    print(f"GPU PCA completed in {end_time - start_time:.4f} seconds")

    return X_train_pca, X_test_pca, components_np, S_np, mean_np

# Perform GPU-accelerated PCA
# X_train_transformed, X_test_transformed, components, S, mean = gpu_pca(X_train, X_test, n_components)

# print("Training set shape after PCA:", X_train_transformed.shape)
# print("Test set shape after PCA:", X_test_transformed.shape)

# Reshape components to eigenfaces for visualization
#eigenfaces = components.reshape((n_components, h, w))

# # Qualitative evaluation of the predictions using matplotlib
# def plot_gallery(images, titles, h, w, n_row=3, n_col=4):
#     """Helper function to plot a gallery of portraits"""
#     plt.figure(figsize=(1.8 * n_col, 2.4 * n_row))
#     plt.subplots_adjust(bottom=0, left=.01, right=.99, top=.90, hspace=.35)
#     for i in range(n_row * n_col):
#         plt.subplot(n_row, n_col, i + 1)
#         plt.imshow(images[i].reshape((h, w)), cmap=plt.cm.gray)
#         plt.title(titles[i], size=12)
#         plt.xticks(())
#         plt.yticks(())

# eigenface_titles = ["eigenface %d" % i for i in range(eigenfaces.shape[0])]
# plot_gallery(eigenfaces, eigenface_titles, h, w)
# plt.show()

# # Evaluating the performance of dimensionality reduction
# explained_variance = (S ** 2) / (n_samples - 1)
# total_var = explained_variance.sum()
# explained_variance_ratio = explained_variance / total_var
# ratio_cumsum = np.cumsum(explained_variance_ratio)

# print("Explained variance ratio shape:", ratio_cumsum.shape)
# eigenvalueCount = np.arange(n_components)
# plt.figure(figsize=(10, 6))
# plt.plot(eigenvalueCount, ratio_cumsum[:n_components])
# plt.title('Cumulative Explained Variance Ratio')
# plt.xlabel('Number of Components')
# plt.ylabel('Cumulative Explained Variance Ratio')
# plt.grid(True)
# plt.show()


from tensorflow.keras import layers, models
import tensorflow as tf

# Configure GPU
print("GPU Available: ", tf.config.list_physical_devices('GPU'))
if tf.config.list_physical_devices('GPU'):
    print("TensorFlow is using GPU")
    # Enable memory growth to avoid allocating all GPU memory at once
    for gpu in tf.config.experimental.list_physical_devices('GPU'):
        tf.config.experimental.set_memory_growth(gpu, True)
else:
    print("TensorFlow is using CPU")

# Using random forest and PCA to classify
print("Training CNN...")
start_time = time.time()

model = models.Sequential([
    layers.Conv2D(32, 3, padding="same", activation="relu", input_shape=(50,37,1)),
    layers.Conv2D(32, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(n_classes, activation="softmax")
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

# Convert from channels-first (N, 1, H, W) to channels-last (N, H, W, 1) format
X_train_keras = np.transpose(X_train, (0, 2, 3, 1))
X_test_keras = np.transpose(X_test, (0, 2, 3, 1))
print("X_train_keras shape:", X_train_keras.shape)

model.fit(X_train_keras, y_train, epochs =5, batch_size = 64, validation_split = 0.1)
model.evaluate(X_test_keras, y_test, verbose = 2)

# # Build random forest
# estimator = RandomForestClassifier(n_estimators=150, max_depth=15, max_features=150, random_state=42)
# estimator.fit(X_train_transformed, y_train)  # expects X as [n_samples, n_features]

# # Make predictions
# predictions = estimator.predict(X_test_transformed)
# correct = predictions == y_test
# total_test = len(X_test_transformed)

end_time = time.time()
print(f"CNN completed in {end_time - start_time:.4f} seconds")

# Print results
# print("\n--- Classification Results ---")
# print("Total Testing samples:", total_test)
# print("Total Correct predictions:", np.sum(correct))
# print("Accuracy: {:.4f}".format(np.sum(correct)/total_test))
# print("\nDetailed Classification Report:")
# print(classification_report(y_test, predictions, target_names=target_names))

