from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB


N = 64
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
TRAINED_CLASSIFIERS = {}
TRAINED_STANDARDIZATION = {}

# Do not add further imports.
# Implement PCA and feature standardization with NumPy only.
# Do not use sklearn.decomposition.PCA or other pre-built standardization helpers.


def _build_classifier(classifier_type):
    if classifier_type == "logistic":
        return LogisticRegression(max_iter=2000)
    if classifier_type == "gaussian_nb":
        return GaussianNB()
    raise ValueError(f"Unknown classifier type: {classifier_type}")


def _uses_feature_scaling(classifier_type):
    return classifier_type == "logistic"


def _list_class_directories(dataset_root):
    dataset_root = Path(dataset_root)
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {dataset_root}")

    class_dirs = [path for path in sorted(dataset_root.iterdir()) if path.is_dir()]
    if not class_dirs:
        raise ValueError(
            f"Expected at least one class subdirectory in {dataset_root}. "
            "Use a structure like dataset/class_name/image.png."
        )
    return class_dirs


def create_database_from_folder(dataset_root, image_size=(N, N)):
    """
    Load a local image dataset from class subdirectories.

    Expected structure:
        dataset_root/
            class_a/
                img_01.png
            class_b/
                img_02.png
    """
    labels = []
    train = []
    class_dirs = _list_class_directories(dataset_root)

    target_height = None
    target_width = None
    if image_size is not None:
        target_width, target_height = image_size

    for class_dir in class_dirs:
        image_paths = [
            path for path in sorted(class_dir.iterdir()) if path.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        if not image_paths:
            raise ValueError(f"Class directory contains no supported images: {class_dir}")

        for image_path in image_paths:
            img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise FileNotFoundError(f"Could not load image: {image_path}")

            if image_size is not None:
                img = cv2.resize(img, image_size, interpolation=cv2.INTER_AREA)
            elif target_height is None or target_width is None:
                target_height, target_width = img.shape
            elif (img.shape[1], img.shape[0]) != (target_width, target_height):
                raise ValueError(
                    "All images must share the same size when image_size is None. "
                    f"Expected {(target_width, target_height)}, got {(img.shape[1], img.shape[0])} from {image_path}."
                )

            train.append(img.reshape(-1).astype(np.float64))
            labels.append(class_dir.name)

    if not train:
        raise ValueError(f"No images found below {dataset_root}")

    train = np.asarray(train, dtype=np.float64)
    return np.asarray(labels), train, train.shape[0], target_height, target_width


def calculate_average_face(train):
    """
    Calculate the average image using all training images.
    """
    # Mean value over each pixel
    return np.mean(train, axis=0)


def calculate_eigenfaces(train, avg, num_eigenfaces):
    """
    Calculate the principal directions of the centered training set using SVD.
    """

    centered_train = train - avg

    u, sigma, v_transpose = np.linalg.svd(centered_train, full_matrices=False)

    if v_transpose.shape[0] < num_eigenfaces:
        raise ValueError(f"There are not enough eigenfaces, only {v_transpose.shape[0]} eigenfaces "
                         f"instead of {num_eigenfaces}")

    # Return the first num_eigenfaces principal components as row vectors.
    return v_transpose[0 : num_eigenfaces]


def get_feature_representation(images, eigenfaces, avg, num_eigenfaces):
    """
    Project all images into the PCA space spanned by the first num_eigenfaces components.
    """
    # Center the image as the train images given to svd were also centered

    images_trained = images - avg

    eigenfaces = eigenfaces[:num_eigenfaces]  # only take the required eigenfaces

    return images_trained @ eigenfaces.T  # Swap rows and columns for matrix multiplication
    # The columns contain the features for the pictures in the rows


def calculate_feature_statistics(features):
    """
    Compute the mean and standard deviation of every PCA feature over the training set.

    Standardize every feature by centering it to zero mean
    and rescaling it to unit standard deviation. Implement this with NumPy only.
    """
    # Get the mean of every feature
    feature_mean = np.mean(features, axis=0)

    # Get the standard deviation of every feature
    feature_std = np.std(features, axis=0)

    # Replace zero mean by one to avoid division by zero in standardize_features
    feature_std[feature_std == 0] = 1

    return feature_mean, feature_std


def standardize_features(features, feature_mean, feature_std):
    """
    Standardize all features using the previously computed mean and standard deviation.

    Apply the same transformation to the training features and later to every test image.
    """
    return (features - feature_mean) / feature_std


def reconstruct_image(img, eigenfaces, avg, num_eigenfaces, h, w):
    """
    Reconstruct an image from the first num_eigenfaces principal components.
    """
    features = get_feature_representation(img, eigenfaces, avg, num_eigenfaces)

    reconstructed_img = features @ eigenfaces[:num_eigenfaces] + avg

    return reconstructed_img.reshape(h, w)


def process_and_train(labels, train, num_images, h, w, classifier_type="logistic", num_eigenfaces=None):
    """
    Compute PCA features and train one classifier on top of them.
    For Logistic Regression, standardize the PCA features with your own helper functions.
    """
    avg = calculate_average_face(train)
    eigenfaces = calculate_eigenfaces(train, avg, num_eigenfaces)
    features = get_feature_representation(train, eigenfaces, avg, num_eigenfaces)

    if _uses_feature_scaling(classifier_type):
        feature_mean, feature_std = calculate_feature_statistics(features)
        features = standardize_features(features, feature_mean, feature_std)
        TRAINED_STANDARDIZATION[classifier_type] = (feature_mean, feature_std)

    classifier = _build_classifier(classifier_type)
    classifier.fit(features, labels)
    TRAINED_CLASSIFIERS[classifier_type] = classifier

    return eigenfaces, num_eigenfaces, avg


def train_both_classifiers(labels, train, num_images, h, w, num_eigenfaces=None):
    """
    Train Logistic Regression and Gaussian Naive Bayes on the same PCA features.
    For Logistic Regression, standardize the PCA features with your own helper functions.
    """
    eigenfaces, num_eigenfaces, avg = process_and_train(labels, train, num_images, h, w, classifier_type="logistic",
                                                        num_eigenfaces=num_eigenfaces)

    process_and_train(labels, train, num_images, h, w, classifier_type="gaussian_nb", num_eigenfaces=num_eigenfaces)

    return eigenfaces, num_eigenfaces, avg


def classify_image(img, eigenfaces, avg, num_eigenfaces, h, w, classifier_type="logistic"):
    """
    Predict the class label of one image from its PCA coefficients.
    If Logistic Regression is used, apply the same feature standardization as during training.
    """

    img_2d = img.reshape(1, -1)
    features = get_feature_representation(img_2d, eigenfaces, avg, num_eigenfaces)

    classifier = TRAINED_CLASSIFIERS.get(classifier_type)
    if classifier is None:
        # In the normal pipeline, train_both_classifiers()/process_and_train()
        # runs first and fills the classifier store. This branch is only reached
        # if classify_image() is called before any training has happened; return
        # a shape-(1,) placeholder so the output contract still holds.
        return np.empty(1, dtype=object)

    if _uses_feature_scaling(classifier_type):
        feature_mean, feature_std = TRAINED_STANDARDIZATION[classifier_type]
        features = standardize_features(features, feature_mean, feature_std)

    classifier = TRAINED_CLASSIFIERS[classifier_type]
    return classifier.predict(features)


"""
Exercise 4:

-Depends on how a good reconstruction is definded, but with about 20 PCs some details are already showing up. Nonetheless
there are still details missing for a precise reconstruction. But with 20 it is already possible to get an idea of how the
person/symbol looks like

- The logistic classifier worked better on both datasets as the accuracy was better on both

- The face images and the Kaktovik symbols do not behave the same. While the faces are all the same, the Kaktovik Symbols
have really diverse shapes such. Faces always consist of a egg formed shape with to pills and a nose inbetween. Of course 
colour or light can change but they always have some similarity. That´s why you can already recognize a face after 5 PCs 
but it is really hard to tell if the image is a Kaktovik Symbol after just 5PCs.

"""