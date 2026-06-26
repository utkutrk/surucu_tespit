import os
from ultralytics import YOLO
import yaml

def update_yaml_paths(yaml_path, dataset_dir):
    """
    YOLOv8 eğitiminde path (yol) hatalarını önlemek için data.yaml dosyasındaki
    train, val ve test yollarını mutlak (absolute) yollarla günceller.
    """
    with open(yaml_path, 'r', encoding='utf-8') as file:
        data = yaml.safe_load(file)
    
    # Yolları mutlak (tam) yollar ile değiştiriyoruz
    data['train'] = os.path.join(dataset_dir, 'train', 'images').replace('\\', '/')
    data['val'] = os.path.join(dataset_dir, 'valid', 'images').replace('\\', '/')
    if 'test' in data:
        data['test'] = os.path.join(dataset_dir, 'test', 'images').replace('\\', '/')
        
    # Güncellenmiş veriyi YAML dosyasına geri yazıyoruz
    with open(yaml_path, 'w', encoding='utf-8') as file:
        yaml.dump(data, file, sort_keys=False)
    
    print(f"[BİLGİ] {yaml_path} dosyası mutlak yollar ile güncellendi.")

def main():
    # 1. Veri seti ve YAML dosyasının yollarını belirliyoruz
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(base_dir, 'datasets', 'insan')
    yaml_path = os.path.join(dataset_dir, 'data.yaml')
    
    # Eğer insan klasörü yoksa uyar ve çık
    if not os.path.exists(dataset_dir):
        print(f"[HATA] Veri seti klasörü bulunamadı: {dataset_dir}")
        return
        
    # YOLO'nun doğru klasörleri bulabilmesi için YAML içindeki yolları düzeltiyoruz
    update_yaml_paths(yaml_path, dataset_dir)
    
    print("\n[BİLGİ] İnsan (Person) Tespiti modeli eğitimi başlatılıyor...")
    
    # 2. YOLOv8s modelini yüklüyoruz
    model = YOLO('yolov8s.pt') 
    
    # 3. Eğitimi başlatıyoruz
    # epochs: Eğitim döngüsü sayısı. Test amaçlı 1 yapabilirsiniz, gerçek eğitim için yüksek tutun.
    results = model.train(
        data=yaml_path,
        epochs=30, 
        imgsz=512,
        batch=16,
        project='runs',
        name='insan_model',
        device='0', # Eğer GPU (CUDA) varsa '0', yoksa 'cpu' yapabilirsiniz.
        workers=2   # Windows'ta DataLoader multiprocessing kaynaklı 'CUDA error' sorununu çözer
    )
    
    import shutil
    
    # Model ağırlıklarını weights klasörüne kopyala
    weights_dir = os.path.join(base_dir, 'weights')
    os.makedirs(weights_dir, exist_ok=True)
    
    # YOLO'nun kaydettiği dizini dinamik olarak al
    save_dir = model.trainer.save_dir
    best_pt_path = os.path.join(save_dir, 'weights', 'best.pt')
    target_pt_path = os.path.join(weights_dir, 'insan_model.pt')
    
    if os.path.exists(best_pt_path):
        shutil.copy(best_pt_path, target_pt_path)
        print(f"\n[BİLGİ] İnsan modeli eğitimi tamamlandı!")
        print(f"Eğitilmiş model ağırlıkları ftr.pdf standartlarına uygun olarak şuraya kopyalandı: {target_pt_path}")
    else:
        print("\n[HATA] Eğitim tamamlandı ancak best.pt dosyası bulunamadı.")

if __name__ == '__main__':
    main()
