"""
Machine Learning model for predicting edge travel times.
Uses road features (road type, length, lanes, max speed) to predict travel time.
"""

from typing import List, Tuple, Dict
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os


class TravelTimePredictionModel:
    """ML model for predicting edge travel times based on road features."""
    
    def __init__(self, model_path: str = None):
        self.model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        self.scaler = StandardScaler()
        self.model_path = model_path
        self.is_trained = False
        self.feature_names = ['length_m', 'speed_kmh', 'lanes', 'max_speed', 'road_type_encoded']
    
    def prepare_features(self, edges: List[Dict]) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        Prepare features from edge data for model training.
        
        Args:
            edges: List of edge dictionaries with keys:
                   - length_m, speed_kmh, lanes, max_speed, travel_time_s, road_type
        
        Returns:
            X: Feature matrix (n_samples, n_features)
            y: Target vector (travel times)
            road_type_map: Dictionary mapping road types to numeric values
        """
        road_types = list(set([e.get('road_type', 'unknown') for e in edges]))
        road_type_map = {rt: i for i, rt in enumerate(road_types)}
        
        X = []
        y = []
        
        for edge in edges:
            road_type_encoded = road_type_map.get(edge.get('road_type', 'unknown'), 0)
            
            features = [
                edge.get('length_m', 100),
                max(edge.get('speed_kmh', 50), 1),  # Avoid division by zero
                edge.get('lanes', 1),
                edge.get('max_speed', 50),
                road_type_encoded
            ]
            
            target = edge.get('travel_time_s', 10)
            
            X.append(features)
            y.append(target)
        
        return np.array(X), np.array(y), road_type_map
    
    def train(self, edges: List[Dict], test_size: float = 0.2) -> Dict:
        """
        Train the ML model on edge data.
        
        Args:
            edges: List of edge dictionaries
            test_size: Fraction of data to use for testing
        
        Returns:
            Dictionary with training metrics
        """
        X, y, self.road_type_map = self.prepare_features(edges)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred_train = self.model.predict(X_train_scaled)
        y_pred_test = self.model.predict(X_test_scaled)
        
        train_mse = mean_squared_error(y_train, y_pred_train)
        test_mse = mean_squared_error(y_test, y_pred_test)
        train_r2 = r2_score(y_train, y_pred_train)
        test_r2 = r2_score(y_test, y_pred_test)
        
        self.is_trained = True
        
        metrics = {
            'train_mse': train_mse,
            'test_mse': test_mse,
            'train_rmse': np.sqrt(train_mse),
            'test_rmse': np.sqrt(test_mse),
            'train_r2': train_r2,
            'test_r2': test_r2,
            'n_samples': len(X),
            'n_train': len(X_train),
            'n_test': len(X_test)
        }
        
        return metrics
    
    def predict(self, edge_features: Dict) -> float:
        """
        Predict travel time for a single edge.
        
        Args:
            edge_features: Dictionary with keys: length_m, speed_kmh, lanes, max_speed, road_type
        
        Returns:
            Predicted travel time in seconds
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        road_type_encoded = self.road_type_map.get(
            edge_features.get('road_type', 'unknown'), 0
        )
        
        features = np.array([[
            edge_features.get('length_m', 100),
            max(edge_features.get('speed_kmh', 50), 1),
            edge_features.get('lanes', 1),
            edge_features.get('max_speed', 50),
            road_type_encoded
        ]])
        
        features_scaled = self.scaler.transform(features)
        prediction = self.model.predict(features_scaled)[0]
        
        # Ensure prediction is positive and reasonable
        return max(prediction, 0.1)
    
    def predict_batch(self, edges: List[Dict]) -> List[float]:
        """
        Predict travel times for multiple edges.
        
        Args:
            edges: List of edge dictionaries
        
        Returns:
            List of predicted travel times
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        X, _, _ = self.prepare_features(edges)
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)
        
        # Ensure all predictions are positive
        return [max(p, 0.1) for p in predictions]
    
    def save(self, model_path: str = None) -> None:
        """Save the trained model to disk."""
        path = model_path or self.model_path
        if not path:
            raise ValueError("model_path not specified")
        
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self, path)
    
    def load(self, model_path: str) -> None:
        """Load a trained model from disk."""
        loaded_model = joblib.load(model_path)
        self.__dict__.update(loaded_model.__dict__)
        self.is_trained = True
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance from the trained model."""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        importances = self.model.feature_importances_
        return dict(zip(self.feature_names, importances))
