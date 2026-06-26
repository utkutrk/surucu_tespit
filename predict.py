import os
import json
import cv2
from ultralytics import YOLO

def main():
    # Güven skorları (İhtiyaca göre değiştirebilirsiniz)
    CONF_INSAN = 0.50

    # Kemer sınıfları için bağımsız güven skorları
    CONF_KEMER_CLASSES = {
        'emniyet_kemeri_ihlali': 0.40,  # İhlal tespiti — biraz daha hassas
        'kemer_var': 0.50               # Kemer var — daha emin olmak için yüksek
    }
    CONF_KEMER_DEFAULT = 0.40  # Listede olmayan olası bir sınıf için varsayılan sınır

    # Eylem (Davranış) sınıfları için bağımsız güven skorları
    CONF_EYLEM_CLASSES = {
        'arkaya_bakma': 0.40,
        'esneme': 0.35,
        'etrafa_bakinma': 0.35,
        'sigara_icme': 0.40,
        'su_icme': 0.40,
        'telefonla_konusma': 0.50
    }
    CONF_EYLEM_DEFAULT = 0.40  # Listede olmayan olası bir sınıf için varsayılan sınır

    # Nesne sınıfları için bağımsız güven skorları
    CONF_NESNE_CLASSES = {
        'bilgisayar': 0.40,  # Araç içi bilgisayar/ekran
        'teknocan': 0.40     # Teknocan cihazı
    }
    CONF_NESNE_DEFAULT = 0.38  # Listede olmayan olası bir sınıf için varsayılan sınır

    CROP_PADDING = 50

    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Model yolları (Toplam 4 Ana Model)
    insan_model_path = os.path.join(base_dir, "weights", "insan_model.pt")
    kemer_model_path = os.path.join(base_dir, "weights", "kemer_model.pt")
    eylem_model_path = os.path.join(base_dir, "weights", "surucu_eylemi_model.pt")
    konsol_model_path = os.path.join(base_dir, "weights", "nesneler_model.pt")
    
    test_image_path = "test_fotografi.png" # Test etmek istediğiniz resmi buraya yazın
    
    # Modellerin varlığını kontrol et
    for m_path, m_name in zip([insan_model_path, kemer_model_path, eylem_model_path, konsol_model_path], 
                              ["İnsan Modeli", "Kemer Modeli", "Eylem Modeli", "Konsol/Nesne Modeli"]):
        if not os.path.exists(m_path):
            print(f"[HATA] {m_name} bulunamadı: {m_path}")
            return

    if not os.path.exists(test_image_path):
        print(f"[HATA] Test görseli bulunamadı: {test_image_path}")
        return

    print("[BİLGİ] Tüm Modeller Yüklendi. Sistemin Son Aşaması Başlatılıyor...\n")
    model_insan = YOLO(insan_model_path)
    model_kemer = YOLO(kemer_model_path)
    model_eylem = YOLO(eylem_model_path)
    model_konsol = YOLO(konsol_model_path)
    
    img_orig = cv2.imread(test_image_path)
    if img_orig is None:
        print(f"[HATA] Görsel okunamadı: {test_image_path}")
        return

    img_draw = img_orig.copy()
    tespitler = []
    
    # ---------------- 1. AŞAMA: İNSAN TESPİTİ VE YOLCU SINIFLANDIRMA ----------------
    results_insan = model_insan(test_image_path, conf=CONF_INSAN)
    
    insanlar = []
    for r_insan in results_insan:
        boxes_insan = r_insan.boxes
        for box_i in boxes_insan:
            ix1, iy1, ix2, iy2 = map(int, box_i.xyxy[0])
            conf_i = float(box_i.conf[0])
            cx = (ix1 + ix2) / 2
            insanlar.append({
                'box': box_i,
                'coords': (ix1, iy1, ix2, iy2),
                'conf': conf_i,
                'cx': cx,
                'y2': iy2,
                'rol': None
            })

    # Geometrik konumlara göre (SADECE X ekseni sağ-sol sırası) rol ataması
    # Tüm insanları X eksenine göre soldan sağa sıralıyoruz
    insanlar = sorted(insanlar, key=lambda x: x['cx'])
    
    if len(insanlar) == 1:
        insanlar[0]['rol'] = "sofor"
    elif len(insanlar) == 2:
        insanlar[0]['rol'] = "on_koltuk" # En soldaki
        insanlar[-1]['rol'] = "sofor"    # En sağdaki
    elif len(insanlar) >= 3:
        insanlar[0]['rol'] = "on_koltuk" # En soldaki her zaman ön yolcu
        insanlar[-1]['rol'] = "sofor"    # En sağdaki her zaman şoför
        
        # Ortada kalan herkesi arka koltuk olarak işaretle
        arka_sayac = 1
        for idx in range(1, len(insanlar) - 1):
            insanlar[idx]['rol'] = f"arka_koltuk_{arka_sayac}"
            arka_sayac += 1

    # Şimdi insanları çiz ve modelleri uygula
    for ins in insanlar:
        ix1, iy1, ix2, iy2 = ins['coords']
        rol = ins['rol']
        conf_i = ins['conf']
        
        img_h, img_w = img_draw.shape[:2]
        crop_y1 = max(0, iy1 - CROP_PADDING)
        crop_y2 = min(img_h, iy2 + CROP_PADDING)
        crop_x1 = max(0, ix1 - CROP_PADDING)
        crop_x2 = min(img_w, ix2 + CROP_PADDING)
        
        # İnsanı orijinal tespit boyutunda (dar kutu) sarı ile çiz
        cv2.rectangle(img_draw, (ix1, iy1), (ix2, iy2), (0, 255, 255), 3)
        cv2.putText(img_draw, rol, (ix1, max(20, iy1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        if rol != "sofor":
            # Şoför değilse, sadece json'a yolcu olarak kaydet ve diğer (kemer/eylem) modellere SOKMA
            tespitler.append({
                "zaman_saniye": 0.0,
                "kategori": "yolcular",
                "etiket": rol,
                "confidence_score": round(conf_i, 2)
            })
            continue
            
        # Eğer Şoför ise temiz resimden kırp ve Kemer/Eylem analizine gönder
        person_crop = img_orig[crop_y1:crop_y2, crop_x1:crop_x2].copy()
        
        if person_crop.size > 0:
                
                # ---------------- 2. AŞAMA: KEMER TESPİTİ ----------------
                # Düşük eşikle çalıştırıp per-class filtreleme yapıyoruz
                results_kemer = model_kemer(person_crop, conf=0.10)
                
                en_iyi_kemer_box = None
                en_iyi_kemer_conf = -1
                en_iyi_kemer_label = ""
                
                for r_kemer in results_kemer:
                    boxes_kemer = r_kemer.boxes
                    for box_k in boxes_kemer:
                        conf_k = float(box_k.conf[0])
                        cls_id_k = int(box_k.cls[0])
                        label_k = model_kemer.names[cls_id_k]
                        
                        # Bu sınıf için belirlenmiş özel güven skorunu al
                        gerekli_guven_skoru_k = CONF_KEMER_CLASSES.get(label_k, CONF_KEMER_DEFAULT)
                        
                        # Eşiği geçiyorsa ve şu ana kadarki en iyisinden iyiyse kaydet
                        if conf_k >= gerekli_guven_skoru_k and conf_k > en_iyi_kemer_conf:
                            en_iyi_kemer_conf = conf_k
                            en_iyi_kemer_box = box_k
                            en_iyi_kemer_label = label_k
                
                # Sadece ihlal varsa çiz ve kaydet — kemer_var sessizce görmezden gelinir
                if en_iyi_kemer_box is not None and en_iyi_kemer_label == "emniyet_kemeri_ihlali":
                    kx1, ky1, kx2, ky2 = map(int, en_iyi_kemer_box.xyxy[0])
                    mx1 = crop_x1 + kx1
                    my1 = crop_y1 + ky1
                    mx2 = crop_x1 + kx2
                    my2 = crop_y1 + ky2

                    cv2.rectangle(img_draw, (mx1, my1), (mx2, my2), (0, 0, 255), 3) # Kırmızı
                    text_k = f"emniyet_kemeri_ihlali {en_iyi_kemer_conf:.2f}"
                    cv2.putText(img_draw, text_k, (mx1, max(20, my1 - 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                    tespitler.append({
                        "zaman_saniye": 0.0,
                        "kategori": "sofor_eylemi",
                        "etiket": "emniyet_kemeri_ihlali",
                        "confidence_score": round(en_iyi_kemer_conf, 2)
                    })

                # ---------------- 3. AŞAMA: EYLEM (DAVRANIŞ) TESPİTİ ----------------
                # Modeli düşük bir varsayılan güven ile çalıştırıp, filtrelemeyi kendimiz yapıyoruz
                results_eylem = model_eylem(person_crop, conf=0.10)
                
                # Her sınıf için en iyi tespiti tutacağımız sözlük
                en_iyi_eylemler = {}
                
                for r_eylem in results_eylem:
                    boxes_eylem = r_eylem.boxes
                    for box_e in boxes_eylem:
                        conf_e = float(box_e.conf[0])
                        cls_id_e = int(box_e.cls[0])
                        label_e = model_eylem.names[cls_id_e]
                        
                        # Bu sınıf için belirlenmiş özel güven skorunu al
                        gerekli_guven_skoru = CONF_EYLEM_CLASSES.get(label_e, CONF_EYLEM_DEFAULT)
                        
                        # Eğer tespit edilen güven skoru, bizim belirlediğimiz özel sınırdan yüksekse kabul et
                        if conf_e >= gerekli_guven_skoru:
                            # Eğer bu eylem daha önce kaydedilmediyse veya yeni bulunanın skoru eskisinden yüksekse kaydet
                            if label_e not in en_iyi_eylemler or conf_e > en_iyi_eylemler[label_e]['conf']:
                                en_iyi_eylemler[label_e] = {
                                    'box': box_e,
                                    'conf': conf_e
                                }
                
                # Sadece filtrelenmiş 'en iyi' eylemleri çiz ve kaydet
                for label_e, veri in en_iyi_eylemler.items():
                    conf_e = veri['conf']
                    box_e = veri['box']
                    
                    ex1, ey1, ex2, ey2 = map(int, box_e.xyxy[0])
                    mx1 = crop_x1 + ex1
                    my1 = crop_y1 + ey1
                    mx2 = crop_x1 + ex2
                    my2 = crop_y1 + ey2
                    
                    # Eylemleri Mor renk ile çiz
                    cv2.rectangle(img_draw, (mx1, my1), (mx2, my2), (255, 0, 255), 3)
                    text_e = f"{label_e} {conf_e:.2f}"
                    # Yazıların üst üste binmemesi için Y koordinatını biraz aşağı alıyoruz
                    cv2.putText(img_draw, text_e, (mx1, my2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
                    
                    tespitler.append({
                        "zaman_saniye": 0.0,
                        "kategori": "sofor_eylemi",
                        "etiket": label_e, 
                        "confidence_score": round(conf_e, 2)
                    })

    # ---------------- 4. AŞAMA: NESNE TESPİTİ (KONSOL / BİLGİSAYAR / TEKNOCAN vb.) ----------------
    # Nesneler arabanın herhangi bir yerinde olabileceği için kırpılmış resimde değil, TAM RESİMDE (img_orig) aranır
    # Düşük eşikle çalıştırıp per-class filtreleme yapıyoruz
    results_konsol = model_konsol(img_orig, conf=0.10)
    
    # Her nesne sınıfı için en iyi tespiti tutacağımız sözlük
    en_iyi_nesneler = {}
    
    for r_konsol in results_konsol:
        for box_n in r_konsol.boxes:
            conf_n = float(box_n.conf[0])
            cls_id_n = int(box_n.cls[0])
            label_n = model_konsol.names[cls_id_n]
            
            # Bu sınıf için belirlenmiş özel güven skorunu al
            gerekli_guven_skoru_n = CONF_NESNE_CLASSES.get(label_n, CONF_NESNE_DEFAULT)
            
            # Eşiği geçiyorsa ve bu sınıf için şimdiye kadarki en iyisinden iyiyse kaydet
            if conf_n >= gerekli_guven_skoru_n:
                if label_n not in en_iyi_nesneler or conf_n > en_iyi_nesneler[label_n]['conf']:
                    en_iyi_nesneler[label_n] = {
                        'box': box_n,
                        'conf': conf_n
                    }
    
    # Filtrelenmiş nesneleri çiz ve kaydet
    for label_n, veri in en_iyi_nesneler.items():
        conf_n = veri['conf']
        box_n = veri['box']
        nx1, ny1, nx2, ny2 = map(int, box_n.xyxy[0])
        
        # Nesneleri Açık Mavi/Cyan renk ile çiziyoruz
        cv2.rectangle(img_draw, (nx1, ny1), (nx2, ny2), (255, 255, 0), 2)
        cv2.putText(img_draw, f"{label_n} {conf_n:.2f}", (nx1, max(20, ny1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        tespitler.append({
            "zaman_saniye": 0.0,
            "kategori": "nesneler",
            "etiket": label_n,
            "confidence_score": round(conf_n, 2)
        })

    cv2.imwrite("results_predict.jpg", img_draw)
    print("\n[BİLGİ] Çıkarım Tamamlandı! Sonuç 'results_predict.jpg' olarak kaydedildi.")
    
    print("\n----- TESPİT EDİLEN İHLALLER VE DURUMLAR -----")
    print(json.dumps(tespitler, indent=4, ensure_ascii=False))

if __name__ == "__main__":
    main()
