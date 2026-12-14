"""Problem Set 6: PCA, Boosting, Haar Features, Viola-Jones."""
import numpy as np
import cv2
import os

from helper_classes import WeakClassifier, VJ_Classifier


# assignment code
def load_images(folder, size=(32, 32)):
    """Load images to workspace.

    Args:
        folder (String): path to folder with images.
        size   (tuple): new image sizes

    Returns:
        tuple: two-element tuple containing:
            X (numpy.array): data matrix of flatten images
                             (row:observations, col:features) (float).
            y (numpy.array): 1D array of labels (int).
    """

    images_files = [f for f in os.listdir(folder)]

    X = []
    y = []

    for filename in images_files:
        img = cv2.imread(os.path.join(folder, filename), 0)
        img = cv2.resize(img, size)
        X.append(img.flatten())

        label = int(filename.split('.')[0].replace('subject', ''))
        y.append(label)

    X = np.array(X, dtype=float)
    y = np.array(y)

    return X, y


def split_dataset(X, y, p):
    """Split dataset into training and test sets.

    Let M be the number of images in X, select N random images that will
    compose the training data (see np.random.permutation). The images that
    were not selected (M - N) will be part of the test data. Record the labels
    accordingly.

    Args:
        X (numpy.array): 2D dataset.
        y (numpy.array): 1D array of labels (int).
        p (float): Decimal value that determines the percentage of the data
                   that will be the training data.

    Returns:
        tuple: Four-element tuple containing:
            Xtrain (numpy.array): Training data 2D array.
            ytrain (numpy.array): Training data labels.
            Xtest (numpy.array): Test data test 2D array.
            ytest (numpy.array): Test data labels.
    """

    M = X.shape[0]
    N = int(M * p)

    idx = np.random.permutation(M)
    train_idx = idx[:N]
    test_idx = idx[N:]

    Xtrain = X[train_idx]
    ytrain = y[train_idx]
    Xtest = X[test_idx]
    ytest = y[test_idx]

    return Xtrain, ytrain, Xtest, ytest


def get_mean_face(x):
    """Return the mean face.

    Calculate the mean for each column.

    Args:
        x (numpy.array): array of flattened images.

    Returns:
        numpy.array: Mean face.
    """

    return np.mean(x, axis=0)


def pca(X, k):
    """PCA Reduction method.

    Return the top k eigenvectors and eigenvalues using the covariance array
    obtained from X.


    Args:
        X (numpy.array): 2D data array of flatten images (row:observations,
                         col:features) (float).
        k (int): new dimension space

    Returns:
        tuple: two-element tuple containing
            eigenvectors (numpy.array): 2D array with the top k eigenvectors.
            eigenvalues (numpy.array): array with the top k eigenvalues.
    """

    mean = get_mean_face(X)
    Xc = X - mean
    cov = np.dot(Xc.T, Xc)

    eig_vals, eig_vecs = np.linalg.eigh(cov)

    idx = np.argsort(eig_vals)[::-1][:k]
    eig_vals = eig_vals[idx]
    eig_vecs = eig_vecs[:, idx]

    return eig_vecs, eig_vals


class Boosting:
    """Boosting classifier.

    Args:
        X (numpy.array): Data array of flattened images
                         (row:observations, col:features) (float).
        y (numpy.array): Labels array of shape (observations, ).
        num_iterations (int): number of iterations
                              (ie number of weak classifiers).

    Attributes:
        Xtrain (numpy.array): Array of flattened images (float32).
        ytrain (numpy.array): Labels array (float32).
        num_iterations (int): Number of iterations for the boosting loop.
        weakClassifiers (list): List of weak classifiers appended in each
                               iteration.
        alphas (list): List of alpha values, one for each classifier.
        num_obs (int): Number of observations.
        weights (numpy.array): Array of normalized weights, one for each
                               observation.
        eps (float): Error threshold value to indicate whether to update
                     the current weights or stop training.
    """

    def __init__(self, X, y, num_iterations):
        self.Xtrain = np.float32(X)
        self.ytrain = np.float32(y)
        self.num_iterations = num_iterations
        self.weakClassifiers = []
        self.alphas = []
        self.num_obs = X.shape[0]
        self.weights = np.array([1.0 / self.num_obs] * self.num_obs)  # uniform weights
        self.eps = 0.0001

    def train(self):
        """Implement the for loop shown in the problem set instructions."""
        for j in range(self.num_iterations):
            self.weights = self.weights / np.sum(self.weights)

            h = WeakClassifier(self.Xtrain, self.ytrain, self.weights)
            h.train()

            predictions = np.array([h.predict(x) for x in self.Xtrain])

            eps_j = np.sum(self.weights[predictions != self.ytrain])

            alpha_j = 0.5 * np.log((1 - eps_j) / eps_j)

            self.weakClassifiers.append(h)
            self.alphas.append(alpha_j)

            if eps_j > self.eps:
                self.weights = self.weights * np.exp(
                    -self.ytrain * alpha_j * predictions)
            else:
                break

    def evaluate(self):
        """Return the number of correct and incorrect predictions.

        Use the training data (self.Xtrain) to obtain predictions. Compare
        them with the training labels (self.ytrain) and return how many
        where correct and incorrect.

        Returns:
            tuple: two-element tuple containing:
                correct (int): Number of correct predictions.
                incorrect (int): Number of incorrect predictions.
        """
        predictions = self.predict(self.Xtrain)
        correct = int(np.sum(predictions == self.ytrain))
        incorrect = int(np.sum(predictions != self.ytrain))
        return correct, incorrect

    def predict(self, X):
        """Return predictions for a given array of observations.

        Use the alpha values stored in self.alphas and the weak classifiers
        stored in self.weakClassifiers.

        Args:
            X (numpy.array): Array of flattened images (observations).

        Returns:
            numpy.array: Predictions, one for each row in X.
        """
        H = np.zeros(X.shape[0])

        for alpha, h in zip(self.alphas, self.weakClassifiers):
            H += alpha * np.array([h.predict(x) for x in X])

        return np.sign(H)


class HaarFeature:
    """Haar-like features.

    Args:
        feat_type (tuple): Feature type {(2, 1), (1, 2), (3, 1), (1, 3), (2, 2)}.
        position (tuple): (row, col) position of the feature's top left corner.
        size (tuple): Feature's (height, width)

    Attributes:
        feat_type (tuple): Feature type.
        position (tuple): Feature's top left corner.
        size (tuple): Feature's height and width.
    """

    def __init__(self, feat_type, position, size):
        self.feat_type = feat_type
        self.position = position
        self.size = size

    @staticmethod
    def _band_edges(start, length, n):
        """Return the n+1 boundaries of n bands sized by int division.

        Each band is `length // n` pixels, except the last one, which also
        absorbs any remainder so the bands fully cover [start, start+length).
        """
        cell = length // n
        edges = [start + i * cell for i in range(n)]
        edges.append(start + length)
        return edges

    def _paint_grid(self, shape, rows, cols):
        """Paint a (rows, cols) grid of white/gray cells at self.position.

        For the (2, 2) feature the diagonal cells are gray and the
        off-diagonal cells are white; for every other feature type the
        cells alternate white/gray starting with white.
        """
        img = np.zeros(shape, dtype=np.uint8)
        row, col = self.position
        height, width = self.size
        row_edges = self._band_edges(row, height, rows)
        col_edges = self._band_edges(col, width, cols)

        for i in range(rows):
            for j in range(cols):
                if rows == 2 and cols == 2:
                    color = 126 if i == j else 255
                else:
                    color = 255 if (i + j) % 2 == 0 else 126
                img[row_edges[i]:row_edges[i + 1],
                    col_edges[j]:col_edges[j + 1]] = color
        return img

    def _create_two_horizontal_feature(self, shape):
        """Create a feature of type (2, 1).

        Use int division to obtain half the height.

        Args:
            shape (tuple):  Array numpy-style shape (rows, cols).

        Returns:
            numpy.array: Image containing a Haar feature. (uint8).
        """

        return self._paint_grid(shape, 2, 1)

    def _create_two_vertical_feature(self, shape):
        """Create a feature of type (1, 2).

        Use int division to obtain half the width.

        Args:
            shape (tuple):  Array numpy-style shape (rows, cols).

        Returns:
            numpy.array: Image containing a Haar feature. (uint8).
        """

        return self._paint_grid(shape, 1, 2)

    def _create_three_horizontal_feature(self, shape):
        """Create a feature of type (3, 1).

        Use int division to obtain a third of the height.

        Args:
            shape (tuple):  Array numpy-style shape (rows, cols).

        Returns:
            numpy.array: Image containing a Haar feature. (uint8).
        """

        return self._paint_grid(shape, 3, 1)

    def _create_three_vertical_feature(self, shape):
        """Create a feature of type (1, 3).

        Use int division to obtain a third of the width.

        Args:
            shape (tuple):  Array numpy-style shape (rows, cols).

        Returns:
            numpy.array: Image containing a Haar feature. (uint8).
        """

        return self._paint_grid(shape, 1, 3)

    def _create_four_square_feature(self, shape):
        """Create a feature of type (2, 2).

        Use int division to obtain half the width and half the height.

        Args:
            shape (tuple):  Array numpy-style shape (rows, cols).

        Returns:
            numpy.array: Image containing a Haar feature. (uint8).
        """

        return self._paint_grid(shape, 2, 2)

    def preview(self, shape=(24, 24), filename=None):
        """Return an image with a Haar-like feature of a given type.

        Function that calls feature drawing methods. Each method should
        create an 2D zeros array. Each feature is made of a white area (255)
        and a gray area (126).

        The drawing methods use the class attributes position and size.
        Keep in mind these are in (row, col) and (height, width) format.

        Args:
            shape (tuple): Array numpy-style shape (rows, cols).
                           Defaults to (24, 24).

        Returns:
            numpy.array: Array containing a Haar feature (float or uint8).
        """

        if self.feat_type == (2, 1):  # two_horizontal
            X = self._create_two_horizontal_feature(shape)

        if self.feat_type == (1, 2):  # two_vertical
            X = self._create_two_vertical_feature(shape)

        if self.feat_type == (3, 1):  # three_horizontal
            X = self._create_three_horizontal_feature(shape)

        if self.feat_type == (1, 3):  # three_vertical
            X = self._create_three_vertical_feature(shape)

        if self.feat_type == (2, 2):  # four_square
            X = self._create_four_square_feature(shape)

        if filename is None:
            filename = "{}_feature.png".format(self.feat_type)
        elif not filename.lower().endswith(".png"):
            filename += ".png"

        os.makedirs("output", exist_ok=True)
        output_path = os.path.join("output", filename)
        if not cv2.imwrite(output_path, X):
            raise IOError("Could not write Haar feature preview: {}".format(output_path))

        return X

    def evaluate(self, ii):
        """Evaluates a feature's score on a given integral image.

        Calculate the score of a feature defined by the self.feat_type.
        Using the integral image and the sum / subtraction of rectangles to
        obtain a feature's value. Add the feature's white area value and
        subtract the gray area.

        For example, on a feature of type (2, 1):
        score = sum of pixels in the white area - sum of pixels in the gray area

        Keep in mind you will need to use the rectangle sum / subtraction
        method and not numpy.sum(). This will make this process faster and
        will be useful in the ViolaJones algorithm.

        Args:
            ii (numpy.array): Integral Image.

        Returns:
            float: Score value.
        """

        row, col = self.position
        height, width = self.size
        rows, cols = self.feat_type

        row_edges = self._band_edges(row, height, rows)
        col_edges = self._band_edges(col, width, cols)

        score = 0.0
        for i in range(rows):
            for j in range(cols):
                cell_sum = self._rect_sum(ii, row_edges[i], col_edges[j],
                                           row_edges[i + 1], col_edges[j + 1])
                if rows == 2 and cols == 2:
                    sign = -1 if i == j else 1
                else:
                    sign = 1 if (i + j) % 2 == 0 else -1
                score += sign * cell_sum

        return score

    @staticmethod
    def _rect_sum(ii, r0, c0, r1, c1):
        """Sum of ii's pixels over rows [r0, r1) and cols [c0, c1)."""
        r1 -= 1
        c1 -= 1
        total = ii[r1, c1]
        if r0 > 0:
            total -= ii[r0 - 1, c1]
        if c0 > 0:
            total -= ii[r1, c0 - 1]
        if r0 > 0 and c0 > 0:
            total += ii[r0 - 1, c0 - 1]
        return total


def convert_images_to_integral_images(images):
    """Convert a list of grayscale images to integral images.

    Args:
        images (list): List of grayscale images (uint8 or float).

    Returns:
        (list): List of integral images.
    """

    return [np.cumsum(np.cumsum(np.array(img, dtype=np.float64), axis=0),
                       axis=1)
            for img in images]


def _cluster_detections(rects):
    """Merge sliding-window detections into a single box around the face.

    A sliding-window scan fires on many overlapping windows around a true
    face, and can also fire sporadically on background false positives.
    Grouping by raw rectangle overlap is unreliable here: since the window
    (24x24) is a large fraction of the image size, windows over visually
    distinct regions (e.g. the real face vs. a false positive elsewhere)
    can still geometrically overlap and get fused into one bad box.

    Instead, windows are grouped by how close their centers are (a window
    one pixel away from its neighbor has nearly identical content, so
    nearby centers reliably indicate "the same detected object"). Only the
    largest cluster (most positive windows / highest-confidence detection)
    is kept and returned as its bounding box, since each target image here
    has exactly one face to find.

    Args:
        rects (list): [x, y, w, h] rectangles, one per positive window.

    Returns:
        list: Zero or one [x, y, w, h] rectangle for the detected face.
    """
    if not rects:
        return []

    n = len(rects)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    window = rects[0][2]
    dist_thresh = window * 0.5
    centers = [(r[0] + r[2] / 2.0, r[1] + r[3] / 2.0) for r in rects]

    for i in range(n):
        for j in range(i + 1, n):
            dx = centers[i][0] - centers[j][0]
            dy = centers[i][1] - centers[j][1]
            if (dx * dx + dy * dy) ** 0.5 <= dist_thresh:
                union(i, j)

    clusters = {}
    for i in range(n):
        clusters.setdefault(find(i), []).append(rects[i])

    largest = max(clusters.values(), key=len)

    xs = [r[0] for r in largest]
    ys = [r[1] for r in largest]
    x2s = [r[0] + r[2] for r in largest]
    y2s = [r[1] + r[3] for r in largest]

    return [[min(xs), min(ys), max(x2s) - min(xs), max(y2s) - min(ys)]]


class ViolaJones:
    """Viola Jones face detection method

    Args:
        pos (list): List of positive images.
        neg (list): List of negative images.
        integral_images (list): List of integral images.

    Attributes:
        haarFeatures (list): List of haarFeature objects.
        integralImages (list): List of integral images.
        classifiers (list): List of weak classifiers (VJ_Classifier).
        alphas (list): Alpha values, one for each weak classifier.
        posImages (list): List of positive images.
        negImages (list): List of negative images.
        labels (numpy.array): Positive and negative labels.
    """
    def __init__(self, pos, neg, integral_images):
        self.haarFeatures = []
        self.integralImages = integral_images
        self.classifiers = []
        self.alphas = []
        self.posImages = pos
        self.negImages = neg
        self.labels = np.hstack((np.ones(len(pos)), -1*np.ones(len(neg))))
        self.threshold = 1.0

    def createHaarFeatures(self):
        # Let's take detector resolution of 24x24 like in the paper
        FeatureTypes = {"two_horizontal": (2, 1),
                        "two_vertical": (1, 2),
                        "three_horizontal": (3, 1),
                        "three_vertical": (1, 3),
                        "four_square": (2, 2)}

        haarFeatures = []
        for _, feat_type in FeatureTypes.items():
            for sizei in range(feat_type[0], 24 + 1, feat_type[0]):
                for sizej in range(feat_type[1], 24 + 1, feat_type[1]):
                    for posi in range(0, 24 - sizei + 1, 4):
                        for posj in range(0, 24 - sizej + 1, 4):
                            haarFeatures.append(
                                HaarFeature(feat_type, [posi, posj],
                                            [sizei, sizej]))
        self.haarFeatures = haarFeatures

    def set_threshold(self, threshold):
        self.threshold = threshold

    def init_train(self):
        """ This function initializes self.scores, self.weights

        Args:
            None

        Returns:
            None
        """
    
        # Use this scores array to train a weak classifier using VJ_Classifier
        # in the for loop below.
        if not self.integralImages or not self.haarFeatures:
            print("No images provided. run convertImagesToIntegralImages() first")
            print("       Or no features provided. run creatHaarFeatures() first")
            return

        self.scores = np.zeros((len(self.integralImages), len(self.haarFeatures)))
        print(" -- compute all scores --")
        for i, im in enumerate(self.integralImages):
            self.scores[i, :] = [hf.evaluate(im) for hf in self.haarFeatures]

        weights_pos = np.ones(len(self.posImages), dtype='float') * 1.0 / (
                           2*len(self.posImages))
        weights_neg = np.ones(len(self.negImages), dtype='float') * 1.0 / (
                           2*len(self.negImages))
        self.weights = np.hstack((weights_pos, weights_neg))

    def train(self, num_classifiers):
        """ Initialize and train Viola Jones face detector

        The function should modify self.weights, self.classifiers, self.alphas, and self.threshold

        Args:
            None

        Returns:
            None
        """
        self.init_train()
        print(" -- select classifiers --")
        for i in range(num_classifiers):
            self.weights = self.weights / np.sum(self.weights)

            vj = VJ_Classifier(self.scores, self.labels, self.weights)
            vj.train()

            predictions = np.array([vj.predict(x) for x in self.scores])
            e = (predictions != self.labels).astype(np.float64)

            beta = vj.error / (1.0 - vj.error)
            self.weights = self.weights * np.power(beta, 1 - e)

            alpha = np.log(1.0 / beta)

            self.classifiers.append(vj)
            self.alphas.append(alpha)


    def predict(self, images):
        """Return predictions for a given list of images.

        Args:
            images (list of element of type numpy.array): list of images (observations).

        Returns:
            list: Predictions, one for each element in images.
        """

        ii = convert_images_to_integral_images(images)

        scores = np.zeros((len(ii), len(self.haarFeatures)))

        # Populate the score location for each classifier 'clf' in
        # self.classifiers.
        for clf in self.classifiers:
            # Obtain the Haar feature id from clf.feature
            feature_id = clf.feature

            # Use this id to select the respective feature object from
            # self.haarFeatures
            feature = self.haarFeatures[feature_id]

            # Add the score value to score[x, feature id] calling the
            # feature's evaluate function. 'x' is each image in 'ii'
            for x, im in enumerate(ii):
                scores[x, feature_id] = feature.evaluate(im)

        result = []

        total_alpha = np.sum(self.alphas)

        # Append the results for each row in 'scores'. This value is obtained
        # using the equation for the strong classifier H(x).
        for x in scores:
            H = sum(alpha * clf.predict(x)
                    for alpha, clf in zip(self.alphas, self.classifiers))

            result.append(1 if H >= self.threshold * 0.5 * total_alpha else -1)

        return result

    def faceDetection(self, image, filename):
        """Scans for faces in a given image.

        Complete this function following the instructions in the problem set
        document.

        Use this function to also save the output image.

        Args:
            image (numpy.array): Input image.
            filename (str): Output image file name.

        Returns:
            None.
        """

        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        h, w = gray.shape
        window = 24

        windows = []
        coords = []
        for r in range(0, h - window + 1):
            for c in range(0, w - window + 1):
                windows.append(gray[r:r + window, c:c + window])
                coords.append((r, c))

        predictions = self.predict(windows)

        if image.ndim == 2:
            output = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            output = image.copy()

        rects = [[c, r, window, window]
                 for (r, c), pred in zip(coords, predictions) if pred == 1]

        for (x, y, bw, bh) in _cluster_detections(rects):
            cv2.rectangle(output, (x, y), (x + bw, y + bh), (0, 255, 0), 1)

        if not filename.lower().endswith(".png"):
            filename += ".png"

        os.makedirs("output", exist_ok=True)
        cv2.imwrite(os.path.join("output", filename), output)

class CascadeClassifier:
    """Viola Jones Cascade Classifier Face Detection Method

    Lesson: 8C-L2, Boosting and face detection

    Args:
        f_max (float): maximum acceptable false positive rate per layer
        d_min (float): minimum acceptable detection rate per layer
        f_target (float): overall target false positive rate
        pos (list): List of positive images.
        neg (list): List of negative images.

    Attributes:
        f_target: overall false positive rate
        classifiers (list): Adaboost classifiers
        train_pos (list of numpy arrays):  
        train_neg (list of numpy arrays): 

    """
    def __init__(self, pos, neg, f_max_rate=0.30, d_min_rate=0.70, f_target = 0.07):
        
        train_percentage = 0.85

        pos_indices = np.random.permutation(len(pos)).tolist()
        neg_indices = np.random.permutation(len(neg)).tolist()

        train_pos_num = int(train_percentage * len(pos))
        train_neg_num = int(train_percentage * len(neg))

        pos_train_indices = pos_indices[:train_pos_num]
        pos_validate_indices = pos_indices[train_pos_num:]

        neg_train_indices = neg_indices[:train_neg_num]
        neg_validate_indices = neg_indices[train_neg_num:]

        self.train_pos = [pos[i] for i in pos_train_indices]
        self.train_neg = [neg[i] for i in neg_train_indices]

        self.validate_pos = [pos[i] for i in pos_validate_indices]
        self.validate_neg = [neg[i] for i in neg_validate_indices]

        self.f_max_rate = f_max_rate
        self.d_min_rate = d_min_rate
        self.f_target = f_target
        self.classifiers = []

    def predict(self, classifiers, img):
        """Predict face in a single image given a list of cascaded classifiers

        Args:
            classifiers (list of element type ViolaJones): list of ViolaJones classifiers to predict 
                where index i is the i'th consecutive ViolaJones classifier
            img (numpy.array): Input image

        Returns:
            Return 1 (face detected) or -1 (no face detected)
        """

        for clf in classifiers:
            if clf.predict([img])[0] != 1:
                return -1

        return 1

    def evaluate_classifiers(self, pos, neg, classifiers):
        """ 
        Given a set of classifiers and positive and negative set
        return false positive rate and detection rate 

        Args:
            pos (list): List of positive images.
            neg (list): List of negative images.
            classifiers (list): list of ViolaJones classifiers to predict where index i is the i'th 
                consecutive ViolaJones classifier

        Returns:
            f (float): false positive rate
            d (float): detection rate
            false_positives (list): list of false positive images
        """

        detected = sum(1 for img in pos if self.predict(classifiers, img) == 1)
        d = detected / len(pos) if len(pos) > 0 else 0.0

        false_positives = [img for img in neg
                           if self.predict(classifiers, img) == 1]
        f = len(false_positives) / len(neg) if len(neg) > 0 else 0.0

        return f, d, false_positives

    def train(self):
        """ 
        Trains a cascaded face detector

        Sets self.classifiers (list): List of ViolaJones classifiers where index i is the i'th consecutive ViolaJones classifier

        Args:
            None

        Returns:
            None

        """
        train_pos = self.train_pos
        train_neg = self.train_neg

        f = f_last = 1.0
        d = d_last = 1.0

        max_rounds_per_stage = 30
        max_stages = 10

        self.classifiers = []

        while f > self.f_target and len(self.classifiers) < max_stages:
            images = train_pos + train_neg
            integral_images = convert_images_to_integral_images(images)

            vj = ViolaJones(train_pos, train_neg, integral_images)
            vj.createHaarFeatures()
            vj.init_train()

            n_i = 0
            while (f > self.f_max_rate * f_last and
                   n_i < max_rounds_per_stage):
                n_i += 1

                self._boost_round(vj)
                vj.set_threshold(1.0)

                test_classifiers = self.classifiers + [vj]
                f, d, _ = self.evaluate_classifiers(
                    self.validate_pos, self.validate_neg, test_classifiers)

                decrements = 0
                while d < self.d_min_rate * d_last and decrements < 50:
                    vj.set_threshold(vj.threshold - 0.1)
                    f, d, _ = self.evaluate_classifiers(
                        self.validate_pos, self.validate_neg,
                        test_classifiers)
                    decrements += 1

            f_last = f
            d_last = d
            self.classifiers.append(vj)

            _, _, N = self.evaluate_classifiers(
                train_pos, train_neg, self.classifiers)

            if len(N) == 0:
                break

            train_neg = N

    @staticmethod
    def _boost_round(vj):
        """Run a single AdaBoost round on an already-initialized ViolaJones.

        Equivalent to calling vj.train(n) one classifier at a time, without
        redoing the (expensive) Haar-feature score computation on every
        call.
        """
        vj.weights = vj.weights / np.sum(vj.weights)

        h = VJ_Classifier(vj.scores, vj.labels, vj.weights)
        h.train()

        predictions = np.array([h.predict(x) for x in vj.scores])
        e = (predictions != vj.labels).astype(np.float64)

        beta = h.error / (1.0 - h.error)
        vj.weights = vj.weights * np.power(beta, 1 - e)

        alpha = np.log(1.0 / beta)

        vj.classifiers.append(h)
        vj.alphas.append(alpha)


    def faceDetection(self, image, filename="ps6-5-b-1.jpg"):
        """Scans for faces in a given image using the Cascaded Classifier.

        Complete this function following the instructions in the problem set
        document.

        Use this function to also save the output image.

        Args:
            image (numpy.array): Input image.
            filename (str): Output image file name.

        Returns:
            None.
        """
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        h, w = gray.shape
        window = 24

        output = image.copy() if image.ndim == 3 else cv2.cvtColor(
            image, cv2.COLOR_GRAY2BGR)

        rects = []
        for r in range(0, h - window + 1):
            for c in range(0, w - window + 1):
                patch = gray[r:r + window, c:c + window]
                if self.predict(self.classifiers, patch) == 1:
                    rects.append([c, r, window, window])

        for (x, y, bw, bh) in _cluster_detections(rects):
            cv2.rectangle(output, (x, y), (x + bw, y + bh), (0, 255, 0), 1)

        if not filename.lower().endswith((".png", ".jpg", ".jpeg")):
            filename += ".png"

        os.makedirs("output", exist_ok=True)
        cv2.imwrite(os.path.join("output", filename), output)
