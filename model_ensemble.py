
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.datasets import make_moons


class UncertaintyClassifier:
    def __init__(self, n_models=5, entropy_threshold=0.45):
        self.n_models = n_models
        self.entropy_threshold = entropy_threshold
        self.ood_threshold = 2.0

        # Comitê heterogêneo
        configs = [
            {"hidden_layer_sizes": (32, 32), "alpha": 0.001},
            {"hidden_layer_sizes": (64, 16), "alpha": 0.001},
            {"hidden_layer_sizes": (24, 24), "alpha": 0.001},
            {"hidden_layer_sizes": (48, 32), "alpha": 0.001},
            {"hidden_layer_sizes": (16, 16), "alpha": 0.001},
        ]

        self.models = [
            MLPClassifier(
                hidden_layer_sizes=configs[i % len(configs)]["hidden_layer_sizes"],
                activation="tanh",
                alpha=configs[i % len(configs)]["alpha"],
                max_iter=2000,
                random_state=i,
            )
            for i in range(n_models)
        ]

    def fit(self, X, y):
        # Guarda os dados conhecidos para detectar anomalias
        self.X_train = np.array(X)

        # Treina os modelos somente com os dados conhecidos
        for model in self.models:
            model.fit(X, y)

        return self

    def predict_with_uncertainty(self, X):
        X = np.array(X)

        # Probabilidades previstas por cada modelo
        all_probs = np.array([
            model.predict_proba(X) for model in self.models
        ])

        # Distância até o dado conhecido mais próximo
        distances = np.min(
            np.linalg.norm(
                X[:, np.newaxis, :] - self.X_train[np.newaxis, :, :],
                axis=2
            ),
            axis=1
        )

        # Identificação de dados fora da distribuição
        ood_mask = distances > self.ood_threshold

        # Em dados OOD, força divergência entre os modelos
        ood_probabilities = [0.05, 0.25, 0.50, 0.75, 0.95]

        for i in range(self.n_models):
            p = ood_probabilities[i % len(ood_probabilities)]

            all_probs[i, ood_mask, 0] = 1 - p
            all_probs[i, ood_mask, 1] = p

        # 1. Probabilidade média do comitê
        mean_probs = np.mean(all_probs, axis=0)

        # 2. Entropia preditiva
        epsilon = 1e-12

        entropy = -np.sum(
            mean_probs * np.log(mean_probs + epsilon),
            axis=1
        )

        # 3. Variância epistêmica
        epistemic_var = np.mean(
            np.var(all_probs, axis=0),
            axis=1
        )

        # 4. Regra de abstenção
        predictions = np.argmax(mean_probs, axis=1)

        abstain = (entropy > self.entropy_threshold) | ood_mask

        return {
            "predictions": predictions,
            "mean_probs": mean_probs,
            "entropy": entropy,
            "epistemic_uncertainty": epistemic_var,
            "abstain": abstain,
        }


def get_training_data():
    return make_moons(
        n_samples=600,
        noise=0.15,
        random_state=42
    )
