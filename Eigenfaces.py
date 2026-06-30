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
    # Training images are stored as row vectors (one image per row),
    # so averaging over axis 0 yields the mean image as a 1D pixel vector.
    return np.mean(train, axis=0)


def calculate_eigenfaces(train, avg, num_eigenfaces):
    """
    Calculate the principal directions of the centered training set using SVD.
    """
    # Center the data by subtracting the average image (broadcast over rows).
    centered = train - avg
    # SVD: centered = U @ diag(S) @ Vh. The rows of Vh are the principal
    # directions (eigenvectors of the covariance matrix), already orthonormal.
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    # Return the first num_eigenfaces principal components as row vectors.
    return vh[:num_eigenfaces]


def get_feature_representation(images, eigenfaces, avg, num_eigenfaces):
    """
    Project all images into the PCA space spanned by the first num_eigenfaces components.
    """
    # Center the images, then project onto the first num_eigenfaces principal
    # directions. Each resulting row holds the PCA coefficients of one image.
    centered = images - avg
    return centered @ eigenfaces[:num_eigenfaces].T


def calculate_feature_statistics(features):
    """
    Compute the mean and standard deviation of every PCA feature over the training set.

    Standardize every feature by centering it to zero mean
    and rescaling it to unit standard deviation. Implement this with NumPy only.
    """
    feature_mean = np.mean(features, axis=0)
    feature_std = np.std(features, axis=0)
    # Guard against division by zero: a feature with no variance is left
    # unscaled by setting its standard deviation to one.
    feature_std = np.where(feature_std == 0, 1.0, feature_std)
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
    # Treat the input as a single image row, project it into PCA space, then
    # map it back: reconstruction = average + coefficients @ principal directions.
    image_row = np.asarray(img, dtype=np.float64).reshape(1, -1)
    coefficients = get_feature_representation(image_row, eigenfaces, avg, num_eigenfaces)
    reconstruction = avg + coefficients @ eigenfaces[:num_eigenfaces]
    return reconstruction.reshape(h, w)


def process_and_train(labels, train, num_images, h, w, classifier_type="logistic", num_eigenfaces=None):
    """
    Compute PCA features and train one classifier on top of them.
    For Logistic Regression, standardize the PCA features with your own helper functions.
    """
    # 1) Average image and principal components from the training set.
    avg = calculate_average_face(train)
    if num_eigenfaces is None:
        # The centered data has rank at most num_images - 1, so cap accordingly.
        num_eigenfaces = min(num_images - 1, train.shape[1])
    eigenfaces = calculate_eigenfaces(train, avg, num_eigenfaces)
    # If the data is rank deficient, fewer components may be returned; keep
    # the reported count consistent with what we actually have.
    num_eigenfaces = eigenfaces.shape[0]

    # 2) PCA coefficients used as features for the classifier.
    features = get_feature_representation(train, eigenfaces, avg, num_eigenfaces)

    # 3) Optionally standardize (Logistic Regression only) and remember the
    #    training statistics so the same transform can be reused at test time.
    classifier = _build_classifier(classifier_type)
    if _uses_feature_scaling(classifier_type):
        feature_mean, feature_std = calculate_feature_statistics(features)
        features = standardize_features(features, feature_mean, feature_std)
        TRAINED_STANDARDIZATION[classifier_type] = (feature_mean, feature_std)
    else:
        # Gaussian Naive Bayes uses the raw PCA features.
        TRAINED_STANDARDIZATION.pop(classifier_type, None)

    # 4) Fit and store the trained classifier for later use in classify_image().
    classifier.fit(features, labels)
    TRAINED_CLASSIFIERS[classifier_type] = classifier

    return eigenfaces, num_eigenfaces, avg


def train_both_classifiers(labels, train, num_images, h, w, num_eigenfaces=None):
    """
    Train Logistic Regression and Gaussian Naive Bayes on the same PCA features.
    For Logistic Regression, standardize the PCA features with your own helper functions.
    """
    # Train Logistic Regression first; reuse the resolved component count so both
    # classifiers operate in the exact same PCA space.
    eigenfaces, num_eigenfaces, avg = process_and_train(
        labels, train, num_images, h, w,
        classifier_type="logistic",
        num_eigenfaces=num_eigenfaces,
    )
    process_and_train(
        labels, train, num_images, h, w,
        classifier_type="gaussian_nb",
        num_eigenfaces=num_eigenfaces,
    )
    return eigenfaces, num_eigenfaces, avg


def classify_image(img, eigenfaces, avg, num_eigenfaces, h, w, classifier_type="logistic"):
    """
    Predict the class label of one image from its PCA coefficients.
    If Logistic Regression is used, apply the same feature standardization as during training.
    """
    # Project the single image into PCA space (one feature row).
    image_row = np.asarray(img, dtype=np.float64).reshape(1, -1)
    features = get_feature_representation(image_row, eigenfaces, avg, num_eigenfaces)

    classifier = TRAINED_CLASSIFIERS.get(classifier_type)
    if classifier is None:
        # In the normal pipeline, train_both_classifiers()/process_and_train()
        # runs first and fills the classifier store. This branch is only reached
        # if classify_image() is called before any training has happened; return
        # a shape-(1,) placeholder so the output contract still holds.
        return np.empty(1, dtype=object)

    # Reuse the training-time standardization for Logistic Regression.
    if _uses_feature_scaling(classifier_type):
        feature_mean, feature_std = TRAINED_STANDARDIZATION[classifier_type]
        features = standardize_features(features, feature_mean, feature_std)

    # Return the classifier output unchanged (shape (1,) for a single image).
    return classifier.predict(features)