# 🚀 Spaceship Titanic - Kaggle Competition Lösung

**Eine production-ready Machine Learning Lösung mit modernem Design**  
*by hackbert*

---

## 📊 Ergebnisse

### Cross-Validation Scores:
- **Random Forest**: 79.67% (+/- 0.87%)
- **Gradient Boosting**: 80.19% (+/- 0.68%) ⭐
- **Ensemble (Voting)**: 79.97% (+/- 1.00%)

### Training Accuracy: 92.57%

### Predictions:
- **Transported**: 2,174 Passagiere (50.8%)
- **Not Transported**: 2,103 Passagiere (49.2%)

---

## 🎯 Was macht diese Lösung besonders?

### 1. **Advanced Feature Engineering** 🔧
- **40+ Features** aus 14 Original-Features erstellt
- Intelligente Gruppen-Analyse (Familien & Reisegruppen)
- Cabin-Dekonstruktion (Deck/Nummer/Seite)
- Spending-Pattern-Erkennung
- Altersgruppen-Klassifizierung
- Interaktions-Features zwischen verschiedenen Variablen

### 2. **Ensemble Learning** 🤖
- Kombination aus Random Forest & Gradient Boosting
- Voting Classifier für robuste Predictions
- 5-Fold Stratified Cross-Validation
- Optimierte Hyperparameter

### 3. **Professionelles Design** 🎨
- Moderne Visualisierungen im Hacker-Style
- Dark Theme mit Neon-Akzenten
- Übersichtliche Dashboard-Grafiken
- Production-ready Code-Struktur

### 4. **Vollautomatisiert** ⚡
- Ein Befehl → Fertige Submission
- Automatisches Feature Engineering
- Integrierte Visualisierungen
- Ready-to-upload CSV

---

## 📁 Dateien

```
📦 Output Files
├── 📄 submission.csv              # Kaggle Submission (Upload bereit!)
├── 📊 analysis.png                # Visualisierungs-Dashboard
├── 🐍 spaceship_titanic_solution.py  # Vollständiger Source Code
└── 📖 README.md                   # Diese Dokumentation
```

---

## 🚀 Schnellstart

### Option 1: Direkt die Submission hochladen
1. Download `submission.csv`
2. Gehe zu [Kaggle Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic)
3. Klicke auf "Submit Predictions"
4. Upload die `submission.csv`
5. Check dein Score! 🎯

### Option 2: Code selbst ausführen
```bash
python spaceship_titanic_solution.py
```

Das war's! Die Pipeline läuft komplett automatisch durch.

---

## 🔍 Feature Engineering Details

### Erstellte Features:

#### **Gruppen-Features**
- `GroupSize` - Größe der Reisegruppe
- `IsAlone` - Alleinreisender?
- `IsLargeGroup` - Große Gruppe (>4 Personen)?
- `PersonInGroup` - Position in der Gruppe

#### **Kabinen-Features**
- `Deck` - Deck-Level (A-G)
- `CabinNum` - Kabinennummer
- `Side` - Port (P) oder Starboard (S)
- `HasCabin` - Kabineninformation vorhanden?

#### **Spending-Features**
- `TotalSpending` - Gesamtausgaben
- `AvgSpending` - Durchschnittsausgaben
- `MaxSpending` - Höchste Einzelausgabe
- `SpendingStd` - Streuung der Ausgaben
- `SpentOnLuxury` - Luxus-Amenities genutzt?
- `SpentOnFood` - Food-Services genutzt?

#### **Alters-Features**
- `IsChild` - Kind (<13 Jahre)?
- `IsTeen` - Teenager (13-19)?
- `IsAdult` - Erwachsener (20-59)?
- `IsSenior` - Senior (60+)?
- `AgeGroup` - Detaillierte Altersgruppe (0-5)

#### **CryoSleep-Interaktionen**
- `CryoAndNoSpending` - CryoSleep + keine Ausgaben
- `NotCryoButNoSpending` - Wach aber keine Ausgaben

#### **VIP-Features**
- `VIPandSpending` - VIP mit hohen Ausgaben
- `VIP_x_Luxury` - VIP × Luxury-Spending

#### **Familien-Features**
- `FamilySize` - Anzahl Familienmitglieder (gleicher Nachname)
- `NameLength` - Länge des Namens

#### **Interaktions-Features**
- `Age_x_Spending` - Alter × Ausgaben
- `GroupSize_x_Spending` - Gruppengröße × Ausgaben

---

## 📊 Visualisierungen

Die `analysis.png` enthält:

1. **Target Distribution** - Verteilung der Transported-Klasse
2. **Feature Importance** - Top 15 wichtigste Features
3. **Age Distribution** - Altersverteilung nach Outcome
4. **Spending Analysis** - Durchschnittliche Ausgaben pro Amenity

---

## 🎨 Design-Philosophie

### Moderne Tech-Ästhetik
- **Dark Background** für professionellen Look
- **Neon-Akzente** (#00ff41, #4ecdc4, #ff6b6b) im Hacker-Style
- **Klare Typografie** mit UTF-8 Box-Drawing
- **Informative Visualisierungen** mit hohem Signal-to-Noise

### Code-Qualität
- **Modular & Wiederverwendbar**
- **Dokumentierte Funktionen**
- **Type Hints** (wo möglich)
- **Error Handling**
- **Production-Ready**

---

## 🧠 Machine Learning Details

### Modell-Architektur

#### Random Forest
```python
RandomForestClassifier(
    n_estimators=500,      # Mehr Bäume = Stabilere Predictions
    max_depth=12,          # Verhindert Overfitting
    min_samples_split=5,   # Minimum für Split
    min_samples_leaf=2,    # Minimum pro Blatt
    max_features='sqrt',   # Feature Subsample
    random_state=42,
    n_jobs=-1             # Alle CPU-Kerne nutzen
)
```

#### Gradient Boosting
```python
GradientBoostingClassifier(
    n_estimators=300,       # Anzahl Boosting-Stages
    learning_rate=0.05,     # Langsames Lernen = Bessere Generalisierung
    max_depth=6,            # Tiefe der Entscheidungsbäume
    min_samples_split=5,
    min_samples_leaf=2,
    subsample=0.8,          # Stochastisches Gradient Boosting
    random_state=42
)
```

#### Ensemble (Voting Classifier)
- **Soft Voting**: Nutzt Wahrscheinlichkeiten statt Hard Predictions
- **Kombiniert Stärken** beider Modelle
- **Reduziert Variance**

---

## 📈 Performance-Optimierungen

### Was funktioniert gut:
✅ Gruppen-Features (Familien reisen zusammen)  
✅ CryoSleep-Spending-Interaktionen (Logische Constraints)  
✅ Cabin-Dekonstruktion (Deck-Level wichtig)  
✅ Altersgruppen (Verschiedene Verhaltensmuster)  
✅ Spending-Patterns (Luxury vs. Basic)

### Weitere Verbesserungsmöglichkeiten:
💡 XGBoost/LightGBM (wenn Packages verfügbar)  
💡 Neural Networks (für komplexe Interaktionen)  
💡 Stacking Ensemble (Meta-Learner)  
💡 Hyperparameter-Tuning mit Optuna  
💡 Feature Selection (Recursive Feature Elimination)

---

## 🛠️ Dependencies

```python
numpy
pandas
matplotlib
seaborn
scikit-learn
```

---

## 📞 Kontakt & Feedback

**Created by**: hackbert  
**Competition**: Kaggle Spaceship Titanic  
**Version**: 2.0  
**Date**: Januar 2026

---

## 🎯 Nächste Schritte

### Für noch bessere Ergebnisse:

1. **Hyperparameter Tuning**
   ```python
   from sklearn.model_selection import GridSearchCV
   # Systematisches Tuning der Parameter
   ```

2. **Feature Selection**
   ```python
   from sklearn.feature_selection import RFE
   # Entferne weniger wichtige Features
   ```

3. **Erweiterte Ensembles**
   ```python
   from sklearn.ensemble import StackingClassifier
   # Meta-Learner für optimale Kombination
   ```

4. **Deep Learning**
   ```python
   import tensorflow as tf
   # Neural Network für komplexe Patterns
   ```

---

## 📝 Lizenz

Dieser Code ist Open Source und kann frei verwendet werden.  
Viel Erfolg bei der Competition! 🚀

---

**Remember**: *The best model is the one you ship!* ✨
