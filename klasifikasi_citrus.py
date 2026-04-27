import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

def main():
    print("=== Program Klasifikasi Citrus (Orange vs Grapefruit) ===\n")
    
    # 1. Memuat Data
    print("[1/4] Memuat dataset 'citrus.csv'...")
    try:
        df = pd.read_csv('citrus.csv')
    except FileNotFoundError:
        print("Error: File 'citrus.csv' tidak ditemukan. Pastikan file berada di direktori yang sama.")
        return
        
    print(f"Jumlah data: {df.shape[0]} baris, {df.shape[1]} kolom.")
    
    # 2. Pra-pemrosesan Data
    print("[2/4] Melakukan pra-pemrosesan data...")
    # Encoding target
    le = LabelEncoder()
    df['name'] = le.fit_transform(df['name']) # 0 untuk kelas pertama, 1 untuk kelas kedua
    
    # Memisahkan fitur (X) dan target (y)
    X = df.drop('name', axis=1)
    y = df['name']
    
    # Train-test split (80% training, 20% testing)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Feature Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 3. Inisialisasi Model
    print("[3/4] Menginisialisasi dan melatih model...")
    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Naive Bayes": GaussianNB(),
        "Support Vector Machine": SVC(kernel='linear', random_state=42)
    }
    
    # 4. Pelatihan dan Evaluasi Model
    print("[4/4] Evaluasi dan Perbandingan Model...\n")
    print("=" * 50)
    for name, model in models.items():
        # Latih model
        model.fit(X_train_scaled, y_train)
        
        # Prediksi
        y_pred = model.predict(X_test_scaled)
        
        # Evaluasi
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Model: {name}")
        print(f"Akurasi: {accuracy * 100:.2f}%")
        print("\nLaporan Klasifikasi:")
        # Menggunakan original classes untuk display
        print(classification_report(y_test, y_pred, target_names=le.classes_))
        print("=" * 50)

if __name__ == "__main__":
    main()
