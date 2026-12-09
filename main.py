import numpy as np
import pandas as pd
import warnings
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import skfuzzy as fuzz
from skfuzzy import control as ctrl

warnings.filterwarnings('ignore')

# =========================================================
# MÓDULO DE DATOS (Genera datos sintéticos si no hay internet)
# =========================================================
def generar_dataset_sintetico(n_muestras=2000):
    np.random.seed(42)
    cultivos = ['rice', 'maize', 'chickpea', 'kidneybeans', 'pigeonpeas', 
                'mothbeans', 'mungbean', 'blackgram', 'lentil', 'pomegranate', 
                'banana', 'mango', 'grapes', 'watermelon', 'muskmelon', 
                'apple', 'orange', 'papaya', 'coconut', 'cotton', 'jute', 'coffee']
    
    datos = []
    for _ in range(n_muestras):
        cultivo = np.random.choice(cultivos)
        N = np.random.randint(0, 140)
        P = np.random.randint(5, 145)
        K = np.random.randint(5, 205)
        temp = np.random.uniform(8, 44)
        hum = np.random.uniform(14, 100)
        ph = np.random.uniform(3.5, 9.9)
        lluvia = np.random.uniform(20, 300)
        datos.append([N, P, K, temp, hum, ph, lluvia, cultivo])
        
    df = pd.DataFrame(datos, columns=['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall', 'label'])
    return df

# =========================================================
# MÓDULO 3: ALGORITMO GENÉTICO
# =========================================================
class AlgoritmoGenetico:
    def __init__(self, X, y, tam_pob=10, gens=5, prob_mut=0.1):
        self.X = X
        self.y = y
        self.n_features = X.shape[1]
        self.tam_pob = tam_pob
        self.gens = gens
        self.prob_mut = prob_mut

    def fitness(self, cromosoma):
        if cromosoma.sum() == 0: return 0
        X_sel = self.X[:, cromosoma.astype(bool)]
        modelo = RandomForestClassifier(n_estimators=20, random_state=42)
        scores = cross_val_score(modelo, X_sel, self.y, cv=3, scoring='f1_weighted')
        return np.mean(scores) - 0.001 * cromosoma.sum()

    def ejecutar(self):
        pob = np.random.randint(2, size=(self.tam_pob, self.n_features))
        mejor_global, mejor_fit = None, -1
        
        for _ in range(self.gens):
            fitness_vals = np.array([self.fitness(ind) for ind in pob])
            idx_mejor = np.argmax(fitness_vals)
            if fitness_vals[idx_mejor] > mejor_fit:
                mejor_fit = fitness_vals[idx_mejor]
                mejor_global = pob[idx_mejor].copy()
            
            nueva_pob = [mejor_global.copy()]
            while len(nueva_pob) < self.tam_pob:
                p1, p2 = pob[np.random.choice(len(pob), 2, replace=False)]
                punto = np.random.randint(1, self.n_features)
                hijo = np.concatenate([p1[:punto], p2[punto:]])
                for i in range(len(hijo)):
                    if np.random.rand() < self.prob_mut:
                        hijo[i] = 1 - hijo[i]
                nueva_pob.append(hijo)
            pob = np.array(nueva_pob)
            
        return mejor_global.astype(bool), mejor_fit

# =========================================================
# MÓDULO 2: LÓGICA DIFUSA
# =========================================================
def recomendar_riego(confianza, temp, hum):
    conf = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'confianza')
    temp_var = ctrl.Antecedent(np.arange(0, 51, 1), 'temperatura')
    hum_var = ctrl.Antecedent(np.arange(0, 101, 1), 'humedad')
    riego = ctrl.Consequent(np.arange(0, 101, 1), 'riego')

    conf['baja'] = fuzz.trimf(conf.universe, [0, 0, 0.5])
    conf['alta'] = fuzz.trimf(conf.universe, [0.5, 1, 1])
    
    temp_var['baja'] = fuzz.trimf(temp_var.universe, [0, 10, 25])
    temp_var['alta'] = fuzz.trimf(temp_var.universe, [20, 50, 50])
    
    hum_var['baja'] = fuzz.trimf(hum_var.universe, [0, 20, 50])
    hum_var['alta'] = fuzz.trimf(hum_var.universe, [40, 100, 100])
    
    riego['bajo'] = fuzz.trimf(riego.universe, [0, 20, 40])
    riego['medio'] = fuzz.trimf(riego.universe, [30, 50, 70])
    riego['alto'] = fuzz.trimf(riego.universe, [60, 80, 100])

    reglas = [
        ctrl.Rule(temp_var['alta'] & hum_var['baja'], riego['alto']),
        ctrl.Rule(temp_var['baja'] & hum_var['alta'], riego['bajo']),
        ctrl.Rule(conf['baja'], riego['medio']),
        ctrl.Rule(conf['alta'] & hum_var['baja'], riego['alto'])
    ]
    
    sistema = ctrl.ControlSystem(reglas)
    sim = ctrl.ControlSystemSimulation(sistema)
    
    sim.input['confianza'] = np.clip(confianza, 0, 1)
    sim.input['temperatura'] = np.clip(temp, 0, 50)
    sim.input['humedad'] = np.clip(hum, 0, 100)
    
    try:
        sim.compute()
        return sim.output['riego']
    except:
        return 50.0

# =========================================================
# PIPELINE PRINCIPAL
# =========================================================
def main():
    print("=== 1. Cargando datos ===")
    df = generar_dataset_sintetico()
    X = df.drop('label', axis=1).values
    y = df['label'].values
    
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)
    
    print("\n=== 2. Módulo 1: ML (RandomForest vs SVM) ===")
    modelos = {
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42),
        'SVM': SVC(kernel='rbf', probability=True, random_state=42)
    }
    
    for nombre, modelo in modelos.items():
        scores = cross_val_score(modelo, X_train, y_train, cv=5, scoring='f1_weighted')
        print(f"{nombre} -> F1 CV: {scores.mean():.4f} (+/- {scores.std():.4f})")
        
    print("\n=== 3. Módulo 3: Algoritmo Genético ===")
    ga = AlgoritmoGenetico(X_train, y_train)
    features_optimas, fitness = ga.ejecutar()
    print(f"Fitness final del GA: {fitness:.4f}")
    print(f"Features seleccionadas (True/False): {features_optimas}")
    
    print("\n=== 4. Reentrenando con features óptimas ===")
    X_train_opt = X_train[:, features_optimas]
    X_test_opt = X_test[:, features_optimas]
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train_opt, y_train)
    y_pred = rf.predict(X_test_opt)
    print(f"Accuracy final en test: {accuracy_score(y_test, y_pred):.4f}")
    
    print("\n=== 5. Módulo 2: Lógica Difusa (Ejemplo de Riego) ===")
    nivel_riego = recomendar_riego(confianza=0.95, temp=38.0, hum=20.0)
    print(f"Con 38 C y 20% humedad, el nivel de riego recomendado es: {nivel_riego:.1f}/100")

if __name__ == "__main__":
    main()
