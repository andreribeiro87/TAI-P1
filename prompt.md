# Prompt

This project is an arithmetic coding compressor. It has several models implemented at #models and transformations (e.g. BWT, MTF) at #file:transforms.

To choose the best transformations and models, I developed an MLP model and an XGBoost model, respectively, to predict the best transformations and models for a given file. The MLP model is implemented at #models/train_learned_reorder.py and the XGBoost model is implemented at #models/xgboost_empirical.py and #models/train_xgboost.py.

The MLP training charts can be viewed at #mlp_training.png. The result of the training is as follows, and it stabilized here after the 150th epoch:

```json
{
  "_runtime": 11,
  "_step": 199,
  "_timestamp": 1775843279.9437602,
  "_wandb.runtime": 11,
  "ema_loss": 1.2784711128043256,
  "epoch": 200,
  "epoch_time": 0.02095341682434082,
  "global_step": 1400,
  "learning_rate": 0.001,
  "train_loss": 1.2615701130458288,
  "val_accuracy": 0.38537549407114624,
  "val_loss": 1.860028862953186
}
```

I've achieved closed to 0.8 in the `val_accuracy` before, with a better loss. And the real world performance, although acceptable, is not the best. The chain logic is needed to reduce the number of candidates, but try to find if there are better chains.

For the XGBoost training, here's the result:

```json
{
  "_runtime": 5,
  "_step": 0,
  "_timestamp": 1775863798.1642716,
  "_wandb.runtime": 5,
  "num_samples": 5062,
  "num_transform_chains": 12,
  "oracle_regret": 0.02229028195142746,
  "top1_accuracy": 0.8211462450592886,
  "top3_hit_rate": 0.9723320158102768,
  "val_mae": 0.057985350489616394
}
```

Despite having good results, in the real performance sometimes it doesn't choose the best model (e.g. ppm-lite instead of ppm-z).

Your task is to find better approaches, metrics and features to improve the performance of the MLP and XGBoost models. Rework the architecture if needed. Perform decisive, impactful changes. Don't be afraid to experiment with different approaches. Research on the web if you need to.

By the way, implement a dynamic learning rate as well. Also, plan and implement everything but don't run the training. I want to see the code first before executing it.
