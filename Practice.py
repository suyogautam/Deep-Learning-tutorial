

import numpy as np
import matplotlib.pyplot as plt

# ML
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# DL
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam




def linear_regression_example():
    """
    Train and evaluate a simple Linear Regression model.
    """

    print("\n--- Linear Regression Example ---")

    # Generate synthetic regression data
    X, y = make_regression(
        n_samples=200,
        n_features=1,
        noise=15,
        random_state=42
    )

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)

    # Evaluate
    mse = mean_squared_error(y_test, y_pred)
    print(f"Mean Squared Error: {mse:.2f}")

    # Visualization
    plt.figure(figsize=(6, 4))
    plt.scatter(X_test, y_test, label="True values", alpha=0.6)
    plt.plot(X_test, y_pred, color="red", label="Predicted line")
    plt.title("Linear Regression Result")
    plt.xlabel("X")
    plt.ylabel("y")
    plt.legend()
    plt.tight_layout()
    plt.show()




def neural_network_example():
    """
    Train a simple feed-forward neural network on synthetic data.
    """

    print("\n--- Neural Network Example ---")

    # Generate synthetic data
    X = np.random.rand(500, 2)
    y = (X[:, 0] + X[:, 1] > 1).astype(int)  # Simple classification rule

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Build model
    model = Sequential([
        Dense(16, activation="relu", input_shape=(2,)),
        Dense(8, activation="relu"),
        Dense(1, activation="sigmoid")
    ])

    # Compile model
    model.compile(
        optimizer=Adam(learning_rate=0.01),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    # Train model
    history = model.fit(
        X_train,
        y_train,
        epochs=30,
        batch_size=16,
        validation_split=0.2,
        verbose=0
    )

    # Evaluate
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Accuracy: {accuracy:.3f}")

    # Plot training history
    plt.figure(figsize=(6, 4))
    plt.plot(history.history["accuracy"], label="Train Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title("Neural Network Training")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.show()



if __name__ == "__main__":
    linear_regression_example()
    neural_network_example()
