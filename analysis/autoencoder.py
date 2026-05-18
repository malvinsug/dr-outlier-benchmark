import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK

from evaluation import IsolationForestEvaluator


class AutoencoderTrainer:
    """
    Builds, trains, and extracts latent representations from a symmetric
    Autoencoder.

    Architecture
    ------------
    Input → [hidden_layers] → Latent (bottleneck) → [mirror hidden_layers] → Output
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def build(self, input_dim: int, latent_dim: int):
        """
        Build encoder and full autoencoder models.

        Returns
        -------
        autoencoder : full model (input → reconstruction)
        encoder     : sub-model  (input → latent)
        """
        ac = self.cfg['autoencoder']
        hidden  = ac['hidden_layers']
        act     = ac['activation']
        out_act = ac['output_activation']

        tf.random.set_seed(ac['random_state'])

        # Encoder
        inputs = keras.Input(shape=(input_dim,), name='encoder_input')
        x = inputs
        for units in hidden:
            x = layers.Dense(units, activation=act)(x)
            x = layers.BatchNormalization()(x)
        latent = layers.Dense(latent_dim, activation=act, name='latent')(x)
        encoder = keras.Model(inputs, latent, name='encoder')

        # Decoder
        latent_inputs = keras.Input(shape=(latent_dim,), name='decoder_input')
        x = latent_inputs
        for units in reversed(hidden):
            x = layers.Dense(units, activation=act)(x)
            x = layers.BatchNormalization()(x)
        outputs = layers.Dense(input_dim, activation=out_act, name='reconstruction')(x)
        decoder = keras.Model(latent_inputs, outputs, name='decoder')

        # Full autoencoder
        ae_inputs  = keras.Input(shape=(input_dim,), name='ae_input')
        ae_outputs = decoder(encoder(ae_inputs))
        autoencoder = keras.Model(ae_inputs, ae_outputs, name='autoencoder')
        autoencoder.compile(optimizer=ac['optimizer'], loss=ac['loss'])

        return autoencoder, encoder

    def train(self, X: np.ndarray, latent_dim: int):
        """
        Build and train the autoencoder; return latent representation + artefacts.

        Returns
        -------
        X_latent    : encoded representation (n_samples, latent_dim)
        autoencoder : trained full model
        encoder     : trained encoder sub-model
        history     : Keras History object
        """
        ac = self.cfg['autoencoder']
        autoencoder, encoder = self.build(X.shape[1], latent_dim)

        cb_list = [
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=ac['early_stopping_patience'],
                restore_best_weights=True,
            )
        ]

        history = autoencoder.fit(
            X, X,
            epochs=ac['epochs'],
            batch_size=ac['batch_size'],
            validation_split=ac['validation_split'],
            callbacks=cb_list,
            verbose=0,
        )

        X_latent = encoder.predict(X, verbose=0)
        return X_latent, autoencoder, encoder, history

    def train_all(
        self,
        datasets: dict,
        umap_results: dict,
        evaluator: IsolationForestEvaluator,
    ) -> dict:
        """
        Phase 2: For each dataset set latent_dim = best UMAP n_components,
        train the AE, and evaluate IF on the latent space.
        """
        ae_results = {}
        for name, ds in datasets.items():
            print(f"\n{'='*60}")
            print(f"Training Autoencoder for: {name}")

            best_umap = umap_results[name]['best_params']
            latent_dim   = best_umap['n_components']
            n_estimators = best_umap['n_estimators']
            contamination = ds['contamination']

            print(f"Latent dim (= UMAP n_components): {latent_dim}")
            print(f"n_estimators (shared with UMAP run): {n_estimators}")

            X_latent, ae_model, encoder, history = self.train(ds['X_scaled'], latent_dim)
            metrics = evaluator.evaluate(
                X_latent, ds['y'],
                n_estimators=n_estimators,
                contamination=contamination,
            )

            ae_results[name] = {
                'latent_dim': latent_dim,
                'metrics': metrics,
                'X_latent': X_latent,
                'history': history,
            }

            m = metrics
            print(f"ROC-AUC: {m['roc_auc']:.4f} | AP: {m['average_precision']:.4f}"
                  f" | F1: {m['f1_score']:.4f}")

        return ae_results
    
class AutoencoderOptimiser:
    """
    Jointly optimises the Autoencoder latent dimension and Isolation Forest
    n_estimators via Hyperopt TPE. All other AE hyperparameters are fixed
    from the config (batch_size, epochs, etc.).
    """

    def __init__(
        self,
        cfg: dict,
        trainer: AutoencoderTrainer,
        evaluator: IsolationForestEvaluator,
        max_evals: int = 60,
    ):
        self.cfg       = cfg
        self.trainer   = trainer
        self.evaluator = evaluator
        self.max_evals = max_evals

    def _build_space(self, pca_res: dict) -> dict:
        ifc = self.cfg['isolation_forest']
        low, high = pca_res['low'], pca_res['high']
        return {
            'latent_dim':   hp.quniform('latent_dim', low, high, 1),
            'n_estimators': hp.quniform('n_estimators',
                                        ifc['n_estimators']['low'],
                                        ifc['n_estimators']['high'],
                                        ifc['n_estimators']['q']),
        }

    def optimise(self, ds: dict, pca_res: dict) -> dict:
        """Run Hyperopt for a single dataset and return results."""
        X             = ds['X_scaled']
        y             = ds['y']
        contamination = ds['contamination']
        ac            = self.cfg['autoencoder']
        ifc           = self.cfg['isolation_forest']

        space = self._build_space(pca_res)

        def objective(params):
            try:
                X_latent, _, _, _ = self.trainer.train(X, int(params['latent_dim']))
                metrics = self.evaluator.evaluate(
                    X_latent, y,
                    n_estimators=int(params['n_estimators']),
                    contamination=contamination,
                )
                loss = -metrics['roc_auc']
            except Exception:
                loss = 0.0
                metrics = {'roc_auc': 0.0, 'average_precision': 0.0, 'f1_score': 0.0}

            return {
                'loss': loss, 'status': STATUS_OK,
                'roc_auc': metrics['roc_auc'],
                'average_precision': metrics['average_precision'],
                'f1_score': metrics['f1_score'],
                'params': params,
            }

        trials = Trials()
        best = fmin(
            fn=objective,
            space=space,
            algo=tpe.suggest,
            max_evals=self.max_evals,
            trials=trials,
            rstate=np.random.default_rng(self.cfg['hyperopt']['random_state']),
        )

        best_latent_dim = int(best['latent_dim'])
        best_n_est      = int(best['n_estimators'])

        # Re-train with best params to obtain final artefacts
        X_latent, autoencoder, encoder, history = self.trainer.train(X, best_latent_dim)
        final_metrics = self.evaluator.evaluate(
            X_latent, y,
            n_estimators=best_n_est,
            contamination=contamination,
        )

        return {
            'best_params': {
                'latent_dim':   best_latent_dim,
                'batch_size':   ac['batch_size'],
                'epochs':       ac['epochs'],
                'n_estimators': best_n_est,
            },
            'metrics':     final_metrics,
            'X_latent':    X_latent,
            'trials':      trials,
            'autoencoder': autoencoder,
            'encoder':     encoder,
            'history':     history,
        }

    def optimise_all(self, datasets: dict, pca_results: dict) -> dict:
        """Run optimise() for every dataset."""
        ae_opt_results = {}
        for name, ds in datasets.items():
            print(f"\n{'='*60}")
            print(f"Optimizing Autoencoder + IF for: {name}")
            print(f"PCA anchor: {pca_results[name]['anchor']}"
                  f"  range: [{pca_results[name]['low']}, {pca_results[name]['high']}]")
            print(f"Fixed hyperparameters: "
                  f"batch_size={self.cfg['autoencoder']['batch_size']}, "
                  f"epochs={self.cfg['autoencoder']['epochs']}")
            print(f"{'='*60}")

            result = self.optimise(ds, pca_results[name])
            ae_opt_results[name] = result

            p, m = result['best_params'], result['metrics']
            print(f"\nBest optimized params: latent_dim={p['latent_dim']}, n_estimators={p['n_estimators']}")
            print(f"ROC-AUC: {m['roc_auc']:.4f} | AP: {m['average_precision']:.4f}"
                  f" | F1: {m['f1_score']:.4f}")

        return ae_opt_results