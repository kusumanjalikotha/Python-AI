
import numpy as np

# Fixed random seed for reproducibility
rng = np.random.default_rng(42)

# Generate 30 fictional shopping records
group1 = rng.normal([3, 100], [0.7, 15], size=(10, 2))
group2 = rng.normal([8, 300], [0.7, 20], size=(10, 2))
group3 = rng.normal([15, 600], [1.0, 25], size=(10, 2))

shopping_data = np.vstack([group1, group2, group3])

print("FICTIONAL SHOPPING DATA")
print("----------------------")
print("Total shopping records:", len(shopping_data))
print("Features: Visits and Spending")

print("\nGenerated data:")
for index, record in enumerate(shopping_data, start=1):
    print(
        f"Customer {index}: "
        f"Visits = {record[0]:.2f}, "
        f"Spending = {record[1]:.2f}"
    )

print("\nData shape:", shopping_data.shape)
