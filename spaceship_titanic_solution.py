"""
╔══════════════════════════════════════════════════════════════╗
║          SPACESHIP TITANIC - ML SOLUTION v2.0               ║
║          Professional Kaggle Competition Pipeline            ║
║          by hackbert | Production-Ready                      ║
╚══════════════════════════════════════════════════════════════╝
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
import warnings
warnings.filterwarnings('ignore')

# Modernes Design
plt.style.use('dark_background')
sns.set_palette("husl")


class SpaceshipTitanicML:
    """
    State-of-the-Art ML Pipeline für Kaggle Competition
    Features: Advanced Feature Engineering, Ensemble Learning, CV Optimization
    """
    
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = []
        
    def load_data(self):
        """Lade Competition Daten"""
        print("\n" + "="*60)
        print("🚀 SPACESHIP TITANIC - LOADING DATA")
        print("="*60)
        
        self.train = pd.read_csv('/mnt/user-data/uploads/train.csv')
        self.test = pd.read_csv('/mnt/user-data/uploads/test.csv')
        self.sample_sub = pd.read_csv('/mnt/user-data/uploads/sample_submission.csv')
        
        print(f"\n✓ Training Set: {self.train.shape[0]:,} Passagiere")
        print(f"✓ Test Set: {self.test.shape[0]:,} Passagiere")
        print(f"\n🎯 Target Distribution:")
        print(self.train['Transported'].value_counts(normalize=True).round(4))
        
        return self
    
    def engineer_features(self, df, is_train=True):
        """
        🔧 Advanced Feature Engineering
        - Extracts hidden patterns from data
        - Creates interaction features
        - Handles missing values intelligently
        """
        df = df.copy()
        
        # ===== GROUP FEATURES =====
        df['GroupId'] = df['PassengerId'].str.split('_').str[0].astype(int)
        df['PersonInGroup'] = df['PassengerId'].str.split('_').str[1].astype(int)
        df['GroupSize'] = df.groupby('GroupId')['GroupId'].transform('count')
        df['IsAlone'] = (df['GroupSize'] == 1).astype(int)
        df['IsLargeGroup'] = (df['GroupSize'] > 4).astype(int)
        
        # ===== CABIN FEATURES =====
        df['Deck'] = df['Cabin'].str.split('/').str[0]
        df['CabinNum'] = df['Cabin'].str.split('/').str[1].astype(float)
        df['Side'] = df['Cabin'].str.split('/').str[2]
        df['HasCabin'] = df['Cabin'].notna().astype(int)
        
        # ===== NAME FEATURES =====
        df['HasName'] = df['Name'].notna().astype(int)
        df['FirstName'] = df['Name'].str.split().str[0]
        df['LastName'] = df['Name'].str.split().str[-1]
        df['FamilySize'] = df.groupby('LastName')['LastName'].transform('count')
        df['NameLength'] = df['Name'].fillna('').str.len()
        
        # ===== SPENDING FEATURES =====
        spending_cols = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
        
        # Fill missing spending with 0
        for col in spending_cols:
            df[col] = df[col].fillna(0)
        
        df['TotalSpending'] = df[spending_cols].sum(axis=1)
        df['HasSpending'] = (df['TotalSpending'] > 0).astype(int)
        df['NoSpending'] = (df['TotalSpending'] == 0).astype(int)
        df['AvgSpending'] = df['TotalSpending'] / 5
        df['MaxSpending'] = df[spending_cols].max(axis=1)
        df['MinSpending'] = df[spending_cols].min(axis=1)
        df['SpendingStd'] = df[spending_cols].std(axis=1).fillna(0)
        
        # Spending on specific amenities
        df['SpentOnLuxury'] = (df[['Spa', 'VRDeck']].sum(axis=1) > 0).astype(int)
        df['SpentOnFood'] = (df[['RoomService', 'FoodCourt']].sum(axis=1) > 0).astype(int)
        
        # ===== AGE FEATURES =====
        df['Age'] = df['Age'].fillna(df['Age'].median())
        df['IsChild'] = (df['Age'] < 13).astype(int)
        df['IsTeen'] = ((df['Age'] >= 13) & (df['Age'] < 20)).astype(int)
        df['IsAdult'] = ((df['Age'] >= 20) & (df['Age'] < 60)).astype(int)
        df['IsSenior'] = (df['Age'] >= 60).astype(int)
        df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 12, 17, 25, 40, 60, 100], 
                                labels=[0, 1, 2, 3, 4, 5])
        
        # ===== CRYOSLEEP FEATURES =====
        df['CryoSleep'] = df['CryoSleep'].fillna(False).astype(int)
        df['CryoAndNoSpending'] = (df['CryoSleep'] == 1) & (df['TotalSpending'] == 0)
        df['CryoAndNoSpending'] = df['CryoAndNoSpending'].astype(int)
        df['NotCryoButNoSpending'] = (df['CryoSleep'] == 0) & (df['TotalSpending'] == 0)
        df['NotCryoButNoSpending'] = df['NotCryoButNoSpending'].astype(int)
        
        # ===== VIP FEATURES =====
        df['VIP'] = df['VIP'].fillna(False).astype(int)
        df['VIPandSpending'] = (df['VIP'] == 1) & (df['TotalSpending'] > 1000)
        df['VIPandSpending'] = df['VIPandSpending'].astype(int)
        
        # ===== CATEGORICAL ENCODING =====
        cat_cols = ['HomePlanet', 'Destination', 'Deck', 'Side']
        
        for col in cat_cols:
            df[col] = df[col].fillna('Unknown')
            
            if is_train:
                self.label_encoders[col] = LabelEncoder()
                df[col + '_encoded'] = self.label_encoders[col].fit_transform(df[col])
            else:
                # Handle unseen categories in test
                df[col] = df[col].apply(
                    lambda x: x if x in self.label_encoders[col].classes_ else 'Unknown'
                )
                df[col + '_encoded'] = self.label_encoders[col].transform(df[col])
        
        # ===== INTERACTION FEATURES =====
        df['Age_x_Spending'] = df['Age'] * df['TotalSpending']
        df['GroupSize_x_Spending'] = df['GroupSize'] * df['TotalSpending']
        df['VIP_x_Luxury'] = df['VIP'] * df['SpentOnLuxury']
        
        return df
    
    def select_features(self, df):
        """Wähle finale Features für Modell"""
        feature_cols = [
            # Group features
            'GroupSize', 'IsAlone', 'IsLargeGroup', 'PersonInGroup',
            
            # Cabin features
            'CabinNum', 'HasCabin',
            
            # Spending features
            'TotalSpending', 'HasSpending', 'NoSpending', 'AvgSpending',
            'MaxSpending', 'MinSpending', 'SpendingStd',
            'SpentOnLuxury', 'SpentOnFood',
            'RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck',
            
            # Age features
            'Age', 'IsChild', 'IsTeen', 'IsAdult', 'IsSenior', 'AgeGroup',
            
            # Other features
            'CryoSleep', 'VIP', 'FamilySize', 'NameLength',
            
            # Encoded categoricals
            'HomePlanet_encoded', 'Destination_encoded', 'Deck_encoded', 'Side_encoded',
            
            # Interaction features
            'CryoAndNoSpending', 'NotCryoButNoSpending', 'VIPandSpending',
            'Age_x_Spending', 'GroupSize_x_Spending', 'VIP_x_Luxury'
        ]
        
        # Ensure no NaN values
        result = df[feature_cols].copy()
        result['CabinNum'] = result['CabinNum'].fillna(-1)
        result = result.fillna(0)
        
        return result
    
    def prepare_data(self):
        """Bereite Train/Test Daten vor"""
        print("\n" + "="*60)
        print("🔧 FEATURE ENGINEERING")
        print("="*60)
        
        # Engineer features
        train_processed = self.engineer_features(self.train, is_train=True)
        test_processed = self.engineer_features(self.test, is_train=False)
        
        # Select features
        self.X_train = self.select_features(train_processed)
        self.y_train = self.train['Transported'].astype(int)
        self.X_test = self.select_features(test_processed)
        
        print(f"\n✓ Created {len(self.X_train.columns)} features")
        print(f"✓ Feature names: {self.X_train.columns.tolist()[:5]}... (showing first 5)")
        
        self.feature_names = self.X_train.columns.tolist()
        
        return self
    
    def train_ensemble(self):
        """
        🤖 Train Ensemble of Models
        Uses: Random Forest, Gradient Boosting, and Voting Classifier
        """
        print("\n" + "="*60)
        print("🤖 TRAINING ML MODELS")
        print("="*60)
        
        # Define models
        rf = RandomForestClassifier(
            n_estimators=500,
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1
        )
        
        gb = GradientBoostingClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            min_samples_split=5,
            min_samples_leaf=2,
            subsample=0.8,
            random_state=42
        )
        
        # Voting Classifier (Ensemble)
        ensemble = VotingClassifier(
            estimators=[('rf', rf), ('gb', gb)],
            voting='soft'
        )
        
        # Cross-validation
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        print("\n📊 Cross-Validation Scores:")
        print("-" * 40)
        
        # Train and evaluate each model
        models = {
            'Random Forest': rf,
            'Gradient Boosting': gb,
            'Ensemble': ensemble
        }
        
        for name, model in models.items():
            scores = cross_val_score(model, self.X_train, self.y_train, 
                                    cv=cv, scoring='accuracy', n_jobs=-1)
            print(f"  {name:20s}: {scores.mean():.4f} (+/- {scores.std():.4f})")
            self.models[name] = model
        
        # Train final ensemble on full data
        print("\n🎯 Training final ensemble on full dataset...")
        ensemble.fit(self.X_train, self.y_train)
        self.final_model = ensemble
        
        # Training accuracy
        train_pred = ensemble.predict(self.X_train)
        train_acc = accuracy_score(self.y_train, train_pred)
        print(f"✓ Training Accuracy: {train_acc:.4f}")
        
        return self
    
    def generate_submission(self):
        """📝 Generate Kaggle Submission File"""
        print("\n" + "="*60)
        print("📝 GENERATING SUBMISSION")
        print("="*60)
        
        # Make predictions
        predictions = self.final_model.predict(self.X_test)
        
        # Create submission
        submission = pd.DataFrame({
            'PassengerId': self.test['PassengerId'],
            'Transported': predictions.astype(bool)
        })
        
        # Save submission
        submission.to_csv('/mnt/user-data/outputs/submission.csv', index=False)
        
        print(f"\n✓ Predictions generated: {len(predictions):,}")
        print(f"✓ Transported: {predictions.sum():,} ({predictions.mean()*100:.1f}%)")
        print(f"✓ Not Transported: {(~predictions.astype(bool)).sum():,} ({(1-predictions.mean())*100:.1f}%)")
        print(f"\n💾 Submission saved: submission.csv")
        
        return submission
    
    def visualize_results(self):
        """📊 Create beautiful visualizations"""
        print("\n" + "="*60)
        print("📊 CREATING VISUALIZATIONS")
        print("="*60)
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('🚀 SPACESHIP TITANIC - ML ANALYSIS', 
                     fontsize=20, fontweight='bold', color='#00ff41')
        
        # 1. Target Distribution
        ax1 = axes[0, 0]
        target_counts = self.train['Transported'].value_counts()
        colors = ['#ff6b6b', '#4ecdc4']
        ax1.bar(['Not Transported', 'Transported'], target_counts.values, 
                color=colors, edgecolor='white', linewidth=2)
        ax1.set_title('Target Distribution', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Count', fontsize=12)
        for i, v in enumerate(target_counts.values):
            ax1.text(i, v + 100, str(v), ha='center', fontweight='bold', fontsize=12)
        
        # 2. Feature Importance (Top 15)
        ax2 = axes[0, 1]
        if hasattr(self.final_model.estimators_[1], 'feature_importances_'):
            importances = self.final_model.estimators_[1].feature_importances_
            indices = np.argsort(importances)[-15:]
            ax2.barh(range(15), importances[indices], color='#4ecdc4', edgecolor='white')
            ax2.set_yticks(range(15))
            ax2.set_yticklabels([self.feature_names[i] for i in indices], fontsize=10)
            ax2.set_title('Top 15 Feature Importance', fontsize=14, fontweight='bold')
            ax2.set_xlabel('Importance', fontsize=12)
        
        # 3. Age Distribution by Target
        ax3 = axes[1, 0]
        transported = self.train[self.train['Transported'] == True]['Age'].dropna()
        not_transported = self.train[self.train['Transported'] == False]['Age'].dropna()
        ax3.hist([not_transported, transported], bins=30, label=['Not Transported', 'Transported'],
                color=['#ff6b6b', '#4ecdc4'], alpha=0.7, edgecolor='white')
        ax3.set_title('Age Distribution by Target', fontsize=14, fontweight='bold')
        ax3.set_xlabel('Age', fontsize=12)
        ax3.set_ylabel('Count', fontsize=12)
        ax3.legend(fontsize=10)
        
        # 4. Spending Distribution
        ax4 = axes[1, 1]
        spending_cols = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
        spending_means = self.train[spending_cols].mean()
        colors_gradient = ['#ff6b6b', '#ff8787', '#ffa07a', '#ffb347', '#ffd700']
        bars = ax4.bar(spending_cols, spending_means, color=colors_gradient, edgecolor='white', linewidth=2)
        ax4.set_title('Average Spending by Amenity', fontsize=14, fontweight='bold')
        ax4.set_ylabel('Average Amount ($)', fontsize=12)
        ax4.set_xticklabels(spending_cols, rotation=45, ha='right')
        
        plt.tight_layout()
        plt.savefig('/mnt/user-data/outputs/analysis.png', dpi=300, bbox_inches='tight',
                   facecolor='#1a1a1a')
        
        print("✓ Visualization saved: analysis.png")
        
        return self
    
    def run_full_pipeline(self):
        """🚀 Execute Complete ML Pipeline"""
        print("\n" + "╔" + "="*58 + "╗")
        print("║" + " "*15 + "SPACESHIP TITANIC ML PIPELINE" + " "*14 + "║")
        print("║" + " "*20 + "by hackbert" + " "*27 + "║")
        print("╚" + "="*58 + "╝")
        
        # Execute pipeline
        self.load_data()
        self.prepare_data()
        self.train_ensemble()
        submission = self.generate_submission()
        self.visualize_results()
        
        print("\n" + "="*60)
        print("✅ PIPELINE COMPLETE!")
        print("="*60)
        print("\n📦 Output Files:")
        print("  • submission.csv   - Ready for Kaggle upload")
        print("  • analysis.png     - Visualization dashboard")
        print("\n🎯 Next Steps:")
        print("  1. Download submission.csv")
        print("  2. Upload to Kaggle Competition")
        print("  3. Check leaderboard score!")
        print("\n" + "="*60 + "\n")
        
        return submission


# ===== MAIN EXECUTION =====
if __name__ == "__main__":
    # Run pipeline
    pipeline = SpaceshipTitanicML()
    submission = pipeline.run_full_pipeline()
