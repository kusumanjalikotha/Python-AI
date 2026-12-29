
import unittest
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA


class TestShoppingClustering(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(42)

        group1 = rng.normal([3, 100], [0.7, 15], size=(10, 2))
        group2 = rng.normal([8, 300], [0.7, 20], size=(10, 2))
        group3 = rng.normal([15, 600], [1.0, 25], size=(10, 2))

        cls.X = np.vstack([group1, group2, group3])
        cls.X_scaled = StandardScaler().fit_transform(cls.X)

    def test_dataset_has_30_records(self):
        self.assertEqual(self.X.shape, (30, 2))

    def test_dataset_has_no_missing_values(self):
        self.assertTrue(np.isfinite(self.X).all())

    def test_scaling_produces_finite_values(self):
        self.assertTrue(np.isfinite(self.X_scaled).all())

    def test_kmeans_produces_three_clusters(self):
        model = KMeans(n_clusters=3, n_init=10, random_state=42)
        labels = model.fit_predict(self.X_scaled)

        self.assertEqual(len(np.unique(labels)), 3)

    def test_hierarchical_produces_three_clusters(self):
        model = AgglomerativeClustering(n_clusters=3)
        labels = model.fit_predict(self.X_scaled)

        self.assertEqual(len(np.unique(labels)), 3)

    def test_dbscan_returns_one_label_per_record(self):
        model = DBSCAN(eps=0.35, min_samples=3)
        labels = model.fit_predict(self.X_scaled)

        self.assertEqual(len(labels), 30)

    def test_pca_returns_two_components(self):
        model = PCA(n_components=2)
        result = model.fit_transform(self.X_scaled)

        self.assertEqual(result.shape, (30, 2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
