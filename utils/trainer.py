# funrec/training/trainer.py
import logging
from typing import Dict, Any, Tuple, List

import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import Dataset, DataLoader

from models.youtubednn import build_youtubednn_model

logger = logging.getLogger(__name__)


class FeatureDictDataset(Dataset):
    def __init__(self, features: Dict[str, np.ndarray], labels: np.ndarray):
        self.features = {
            key: torch.as_tensor(value, dtype=torch.long)
            for key, value in features.items()
        }
        self.labels = torch.as_tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {key: tensor[idx] for key, tensor in self.features.items()}, self.labels[idx]


def positive_sampling_labels(data: Dict, config: Dict) -> Dict:
    features = data['features']
    batch_size = len(features[list(features.keys())[0]])
    all_items = data['all_items']['click_article_id']
    labels = np.ones(batch_size)
    neg_sample = config.get('neg_sample', 20)
    if neg_sample > 0:
        neg_features = {}
        for key in features.keys():
            if key == 'hist_article_id':
                neg_features[key] = np.repeat(features[key], neg_sample, axis=0)
            else:
                if key == 'click_article_id':
                    pos_items = features[key].flatten()
                    neg_items = []
                    for pos_item in pos_items:
                        candidate_items = all_items[all_items != pos_item]
                        if len(candidate_items) == 0:
                            neg = np.array([pos_item])
                        else:
                            replace = len(candidate_items) < neg_sample
                            neg = np.random.choice(candidate_items, neg_sample, replace=replace)
                        neg_items.extend(neg)
                    neg_arr = np.array(neg_items)
                    pos_shape = features[key].shape[1:]
                    if pos_shape:
                        neg_features[key] = neg_arr.reshape(-1, *pos_shape)
                    else:
                        neg_features[key] = neg_arr.reshape(-1)
                else:
                    neg_features[key] = np.repeat(features[key], neg_sample, axis=0)
        for key in features.keys():
            features[key] = np.concatenate([features[key], neg_features[key]], axis=0)
        labels = np.concatenate([
            np.ones(batch_size),
            np.zeros(batch_size * neg_sample)
        ])
    data['features'] = features
    data['labels'] = labels
    return data


def _move_to_device(batch_features: Dict[str, torch.Tensor], device: torch.device):
    return {key: tensor.to(device) for key, tensor in batch_features.items()}


def _evaluate(model, dataloader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    count = 0
    with torch.no_grad():
        for batch_features, batch_labels in dataloader:
            batch_features = _move_to_device(batch_features, device)
            batch_labels = batch_labels.to(device)
            logits = model(batch_features).squeeze(-1)
            loss = loss_fn(logits, batch_labels)
            total_loss += loss.item() * batch_labels.size(0)
            count += batch_labels.size(0)
    return total_loss / count if count else 0.0


def train_model(training_config: Dict, feature_columns: List, processed_data: Dict) -> Tuple:
    build_function = training_config['build_function']
    model_params = training_config.get('model_params', {})
    batch_size = training_config.get('batch_size', 128)
    epochs = training_config.get('epochs', 5)
    verbose = training_config.get('verbose', 1)
    learning_rate = training_config.get('learning_rate', 1e-4)
    loss_name = training_config.get('loss', 'bce')
    data_preprocessing = training_config.get('data_preprocessing', [])

    train_data = {
        'features': {k: np.array(v) for k, v in processed_data['train']['features'].items()},
        'all_items': processed_data['train'].get('all_items', {}),
    }
    for preprocess in data_preprocessing:
        if preprocess['type'] == 'positive_sampling_labels':
            train_data = positive_sampling_labels(train_data, model_params)

    if 'youtubednn' not in build_function:
        raise ValueError(f"Unknown model build function: {build_function}")
    main_model, user_model, item_model = build_youtubednn_model(feature_columns, model_params)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    main_model.to(device)
    user_model.to(device)
    item_model.to(device)

    train_features = train_data['features']
    train_labels = train_data.get('labels', np.ones(len(next(iter(train_features.values())))))

    train_dataset = FeatureDictDataset(train_features, train_labels)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = Adam(main_model.parameters(), lr=learning_rate)

    history = {'train_loss': [], 'val_loss': []}

    test_data = processed_data.get('test', {})
    test_features = test_data.get('features')
    test_labels = test_data.get('labels')
    has_val = test_features is not None and test_labels is not None
    if has_val:
        val_dataset = FeatureDictDataset(test_features, test_labels)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    logger.info(f"Training model with {len(train_labels)} samples on {device}...")
    for epoch in range(1, epochs + 1):
        main_model.train()
        epoch_loss = 0.0
        epoch_count = 0
        for batch_features, batch_labels in train_loader:
            batch_features = _move_to_device(batch_features, device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad()
            logits = main_model(batch_features).squeeze(-1)
            loss = loss_fn(logits, batch_labels)
            loss.backward()
            optimizer.step()
            batch_size_actual = batch_labels.size(0)
            epoch_loss += loss.item() * batch_size_actual
            epoch_count += batch_size_actual
        avg_loss = epoch_loss / epoch_count if epoch_count else 0.0
        history['train_loss'].append(avg_loss)
        if verbose:
            logger.info(f"Epoch {epoch}/{epochs} train_loss={avg_loss:.4f}")
        if has_val:
            val_loss = _evaluate(main_model, val_loader, loss_fn, device)
            history['val_loss'].append(val_loss)
            if verbose:
                logger.info(f"Epoch {epoch}/{epochs} val_loss={val_loss:.4f}")

    main_model.to(torch.device('cpu'))
    user_model.to(torch.device('cpu'))
    item_model.to(torch.device('cpu'))
    return main_model, user_model, item_model