# -*- coding: utf-8 -*-
"""
DeepNetGuard - Gercek Zamanli IDS (Live)
========================================
Egitilmis bir modeli kullanarak Npcap/Scapy uzerinden canli ag trafigini
yakalar ve her paketi normal/saldiri olarak siniflandirir.

Calistirma (Windows'ta yonetici PowerShell onerilir):
    python canli_sistem_npcap.py

NOT: Tek paketten NSL-KDD akis ozelliklerinin tamami birebir uretilemez;
canli mod, egitilmis modeli gercek trafik uzerinde GOSTERIM (demo) amaclidir.
Olcumlenmis dogruluk degerleri NSL-KDD test seti uzerinde gecerlidir.
"""
import torch
import numpy as np
import pickle
import datetime
import time
import os
import sys
import warnings
warnings.filterwarnings('ignore')

from packet_capture import PacketCapture
from model import get_model

# =============================
# AYARLAR
# =============================
# En yuksek dogruluga sahip model varsayilan secildi (cnn1d_ids ~%88.6).
MODEL_NAME = "cnn1d_ids"
MODEL_PATH = f"results/{MODEL_NAME}/{MODEL_NAME}_best.pt"
SCALER_PATH = "scaler.pkl"
PACKET_LOG_FILE = "paketler.txt"

# Bir tahminin "supheli" sayilmasi icin gereken minimum guven esigi.
# Yuksek deger -> daha az false positive.
RISK_THRESHOLD = 0.80

# Bu modeller ikili siniflandirma yapar. Egitimdeki LabelEncoder alfabetik
# sirayla kodlar: 0 = attack, 1 = normal. Sira BU sekilde olmalidir.
BINARY_CLASS_NAMES = ['attack', 'normal']

# Her model mimarisinin son (siniflandirici) katman agirlik anahtari.
# num_classes'i checkpoint'ten otomatik algilamak icin kullanilir.
FINAL_LAYER_KEYS = {
    'simple_dnn': 'network.6.weight',
    'resnet_ids': 'fc_out.weight',
    'lstm_ids': 'fc2.weight',
    'attention_ids': 'fc_out.weight',
    'cnn1d_ids': 'fc.3.weight',
}

# Beyaz liste - bu portlar/protokoller genellikle normal trafiktir
SAFE_PORTS = {443, 53, 22, 25, 110, 143, 993, 995, 8080, 8443, 3389, 5353}
MULTICAST_IPS = ['239.255.255.250', '224.0.0.', '255.255.255.255', '224.0.0.251']
KNOWN_SAFE_IPS = ['8.8.8.8', '8.8.4.4', '1.1.1.1', '1.0.0.1']  # Google DNS, Cloudflare


# =============================
# RENKLER
# =============================
class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'


# =============================
# MODEL & SCALER YUKLEME
# =============================
def load_model_and_scaler():
    """Model ve scaler'i yukler; input_size'i scaler'dan, num_classes'i
    checkpoint'ten otomatik algilar."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError(
            f"Scaler bulunamadi: {SCALER_PATH}\n"
            f"   Once modeli egitin: python train.py {MODEL_NAME} 30 10")

    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model bulunamadi: {MODEL_PATH}\n"
            f"   Once modeli egitin: python train.py {MODEL_NAME} 30 10")

    checkpoint = torch.load(MODEL_PATH, map_location=device)

    # input_size: scaler kac ozellik gormusse model de onu bekler (tutarli)
    input_size = int(getattr(scaler, 'n_features_in_', 41))

    # num_classes: modelin son katmanindan algila
    final_key = FINAL_LAYER_KEYS.get(MODEL_NAME)
    if final_key and final_key in checkpoint:
        num_classes = checkpoint[final_key].shape[0]
    else:
        num_classes = 2  # ikili siniflandirma varsayilani

    print(f"{Colors.GREEN}[+] Model yapisi algilandi:{Colors.ENDC}")
    print(f"    - Mimari    : {MODEL_NAME}")
    print(f"    - Input Size: {input_size}")
    print(f"    - Num Classes: {num_classes}")

    model = get_model(MODEL_NAME, input_size, num_classes)
    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()

    if num_classes == 2:
        class_names = BINARY_CLASS_NAMES
    else:
        class_names = [f'class_{i}' for i in range(num_classes)]

    print(f"{Colors.GREEN}[+] Model yuklendi : {MODEL_PATH}{Colors.ENDC}")
    print(f"{Colors.GREEN}[+] Scaler yuklendi: {SCALER_PATH}{Colors.ENDC}")
    print(f"{Colors.GREEN}[+] Device         : {device}{Colors.ENDC}")
    print(f"{Colors.GREEN}[+] Siniflar       : {class_names}{Colors.ENDC}")
    print(f"{Colors.YELLOW}[!] Risk Esigi     : {RISK_THRESHOLD}{Colors.ENDC}")

    return model, scaler, device, input_size, class_names


# =============================
# PAKET KAYIT SISTEMI
# =============================
class PacketLogger:
    """Paketleri dosyaya kaydeden sinif."""

    def __init__(self, log_file=PACKET_LOG_FILE):
        self.log_file = log_file
        self.initialize_log_file()

    def initialize_log_file(self):
        with open(self.log_file, 'w', encoding='utf-8') as f:
            f.write("=" * 100 + "\n")
            f.write("DeepNetGuard - IDS PAKET KAYIT DOSYASI\n")
            f.write(f"Baslangic: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 100 + "\n\n")
        print(f"{Colors.GREEN}[+] Paket kayit dosyasi olusturuldu: {self.log_file}{Colors.ENDC}")

    def log_packet(self, packet_info, prediction=None, confidence=None, is_anomaly=False):
        timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
        with open(self.log_file, 'a', encoding='utf-8') as f:
            f.write("-" * 100 + "\n")
            f.write(f"ZAMAN: {timestamp}\n")
            f.write("PAKET BILGISI:\n")
            f.write(f"   Protokol    : {packet_info.get('protocol', 'N/A')}\n")
            f.write(f"   Kaynak      : {packet_info.get('src_ip', 'N/A')}:{packet_info.get('src_port', 'N/A')}\n")
            f.write(f"   Hedef       : {packet_info.get('dst_ip', 'N/A')}:{packet_info.get('dst_port', 'N/A')}\n")
            f.write(f"   Boyut       : {packet_info.get('size', 'N/A')} bytes\n")
            f.write(f"   TTL         : {packet_info.get('ttl', 'N/A')}\n")
            if prediction is not None:
                status = "SUPHELI" if is_anomaly else "NORMAL"
                f.write("TAHMIN:\n")
                f.write(f"   Durum       : {status}\n")
                f.write(f"   Sinif       : {prediction}\n")
                f.write(f"   Guven       : {confidence*100:.2f}%\n")
            f.write("\n")

    def log_summary(self, stats):
        with open(self.log_file, 'a', encoding='utf-8') as f:
            f.write("\n" + "=" * 100 + "\n")
            f.write("OZET ISTATISTIKLER\n")
            f.write("=" * 100 + "\n")
            f.write(f"Bitis Zamani      : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Toplam Paket      : {stats.get('total_packets', 0):,}\n")
            f.write(f"Normal Trafik     : {stats.get('normal_count', 0):,} ({stats.get('normal_pct', 0):.1f}%)\n")
            f.write(f"Supheli Trafik    : {stats.get('alert_count', 0):,} ({stats.get('alert_pct', 0):.2f}%)\n")
            f.write(f"Filtrelenen       : {stats.get('filtered_count', 0):,}\n")
            f.write(f"Gecen Sure        : {stats.get('elapsed', 0):.1f} saniye\n")
            f.write(f"Ortalama Hiz      : {stats.get('rate', 0):.1f} paket/saniye\n")
            if stats.get('attack_types'):
                f.write("\nTESPIT EDILEN SALDIRI TURLERI:\n")
                for attack, count in stats['attack_types'].items():
                    f.write(f"   - {attack}: {count:,} adet\n")
            f.write("=" * 100 + "\n")


# =============================
# IDS ANALIZORU
# =============================
class IDSAnalyzer:
    def __init__(self, model, scaler, device, input_size, class_names, enable_logging=True):
        self.model = model
        self.scaler = scaler
        self.device = device
        self.input_size = input_size
        self.class_names = class_names
        self.packet_count = 0
        self.alert_count = 0
        self.filtered_count = 0
        self.attack_detections = {}
        self.start_time = time.time()

        self.enable_logging = enable_logging
        if enable_logging:
            self.logger = PacketLogger()

    def is_likely_normal_traffic(self, packet_info):
        """On filtre: paket muhtemelen normal mi? False positive oranini dusurur."""
        dst_ip = packet_info['dst_ip']
        for multicast_ip in MULTICAST_IPS:
            if dst_ip.startswith(multicast_ip):
                return True
        if packet_info['dst_port'] in SAFE_PORTS:
            return True
        if packet_info['src_ip'] in KNOWN_SAFE_IPS or packet_info['dst_ip'] in KNOWN_SAFE_IPS:
            return True
        if packet_info['size'] < 100:
            return True
        return False

    def analyze_packet(self, features, packet_info):
        self.packet_count += 1
        try:
            # On filtre - muhtemelen normal trafigi dogrudan gecir
            if self.is_likely_normal_traffic(packet_info):
                self.filtered_count += 1
                if self.enable_logging:
                    self.logger.log_packet(packet_info, prediction='normal (filtered)',
                                           confidence=1.0, is_anomaly=False)
                if self.packet_count % 100 == 0:
                    self.print_progress()
                return

            # Normalizasyon
            features = self.scaler.transform(features.reshape(1, -1))
            features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

            x = torch.tensor(features, dtype=torch.float32).to(self.device)

            with torch.no_grad():
                outputs = self.model(x)
                probabilities = torch.softmax(outputs, dim=1)
                score, predicted = probabilities.max(1)
                predicted_class = self.class_names[predicted.item()]
                confidence = score.item()

            is_anomaly = predicted_class != 'normal' and confidence > RISK_THRESHOLD

            if self.enable_logging:
                self.logger.log_packet(packet_info, prediction=predicted_class,
                                       confidence=confidence, is_anomaly=is_anomaly)

            if is_anomaly:
                self.alert_count += 1
                self.attack_detections[predicted_class] = self.attack_detections.get(predicted_class, 0) + 1

                print(f"\n{Colors.RED}{'='*70}{Colors.ENDC}")
                print(f"{Colors.RED}[!] SUPHELI TRAFIK TESPIT EDILDI!{Colors.ENDC}")
                print(f"{Colors.RED}{'='*70}{Colors.ENDC}")
                print(f"{Colors.BOLD}TAHMIN:{Colors.ENDC}")
                print(f"   Sinif: {Colors.RED}{predicted_class.upper()}{Colors.ENDC}")
                print(f"   Guven: {Colors.RED}{confidence*100:.1f}%{Colors.ENDC}")
                print(f"\n{Colors.BOLD}PAKET BILGISI:{Colors.ENDC}")
                print(f"   Protokol: {packet_info['protocol']}")
                print(f"   Kaynak: {packet_info['src_ip']}:{packet_info['src_port']}")
                print(f"   Hedef: {packet_info['dst_ip']}:{packet_info['dst_port']}")
                print(f"   Boyut: {packet_info['size']} bytes")
                print(f"   TTL: {packet_info['ttl']}")
                print(f"\n{Colors.BOLD}ZAMAN:{Colors.ENDC}")
                print(f"   {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                print(f"   Paket #{self.packet_count:,}")
                print(f"{Colors.RED}{'='*70}{Colors.ENDC}\n")
            else:
                if self.packet_count % 100 == 0:
                    self.print_progress()

        except Exception as e:
            print(f"{Colors.YELLOW}[!] Analiz hatasi: {e}{Colors.ENDC}")

    def print_progress(self):
        elapsed = time.time() - self.start_time
        rate = self.packet_count / elapsed if elapsed > 0 else 0
        normal_count = self.packet_count - self.alert_count
        normal_pct = (normal_count / self.packet_count * 100) if self.packet_count > 0 else 0
        print(f"{Colors.CYAN}{self.packet_count:,} paket | "
              f"{normal_count} normal ({normal_pct:.1f}%) | "
              f"{self.filtered_count} filtrelendi | "
              f"{self.alert_count} uyari | "
              f"{rate:.0f} pkt/sn{Colors.ENDC}")

    def print_statistics(self):
        total = self.packet_count
        if total == 0:
            print(f"{Colors.YELLOW}[!] Hic paket yakalanmadi.{Colors.ENDC}")
            return

        elapsed = time.time() - self.start_time
        normal_count = total - self.alert_count

        print(f"\n{Colors.BLUE}{'='*70}{Colors.ENDC}")
        print(f"{Colors.BOLD}{Colors.BLUE}DETAYLI ISTATISTIKLER{Colors.ENDC}")
        print(f"{Colors.BLUE}{'='*70}{Colors.ENDC}\n")

        print(f"{Colors.BOLD}GENEL BILGILER:{Colors.ENDC}")
        print(f"   Toplam Paket: {total:,}")
        print(f"   Normal Trafik: {normal_count:,} ({normal_count/total*100:.1f}%)")
        print(f"   Filtrelenen (On Filtre): {self.filtered_count:,} ({self.filtered_count/total*100:.1f}%)")
        print(f"   Model ile Analiz Edilen: {total - self.filtered_count:,}")
        print(f"   Gecen Sure: {elapsed:.1f} saniye")
        print(f"   Ortalama Hiz: {total/elapsed:.1f} paket/saniye")

        print(f"\n{Colors.BOLD}UYARILAR:{Colors.ENDC}")
        print(f"   Toplam Uyari: {self.alert_count:,}")
        print(f"   Uyari Orani: {(self.alert_count/total*100):.2f}%")

        if self.alert_count > 0:
            print(f"\n{Colors.BOLD}TESPIT EDILEN SALDIRI TURLERI:{Colors.ENDC}")
            for attack, count in sorted(self.attack_detections.items(), key=lambda x: x[1], reverse=True):
                print(f"   {attack}: {count:,} adet ({count/self.alert_count*100:.1f}%)")

        print(f"\n{Colors.BLUE}{'='*70}{Colors.ENDC}\n")

        if self.enable_logging:
            stats = {
                'total_packets': total,
                'normal_count': normal_count,
                'normal_pct': normal_count/total*100,
                'alert_count': self.alert_count,
                'alert_pct': self.alert_count/total*100,
                'filtered_count': self.filtered_count,
                'elapsed': elapsed,
                'rate': total/elapsed,
                'attack_types': self.attack_detections
            }
            self.logger.log_summary(stats)
            print(f"{Colors.GREEN}[+] Tum veriler {PACKET_LOG_FILE} dosyasina kaydedildi{Colors.ENDC}\n")

    def run_real_time(self, interface, max_packets=0, timeout=None):
        print(f"\n{Colors.CYAN}{'='*70}{Colors.ENDC}")
        print(f"{Colors.BOLD}{Colors.CYAN}DeepNetGuard - GERCEK ZAMANLI IDS{Colors.ENDC}")
        print(f"{Colors.CYAN}{'='*70}{Colors.ENDC}\n")

        print(f"{Colors.BOLD}AYARLAR:{Colors.ENDC}")
        print(f"   Ag Arayuzu: {interface}")
        print(f"   Risk Esigi: {RISK_THRESHOLD}")
        print(f"   Kayit Dosyasi: {PACKET_LOG_FILE if self.enable_logging else 'Kapali'}")
        print(f"   Paket Limiti: {'Sinirsiz' if max_packets == 0 else max_packets}")

        print(f"\n{Colors.GREEN}Analiz basliyor... (Durdurmak icin Ctrl+C){Colors.ENDC}\n")

        capture = PacketCapture(interface=interface)
        try:
            capture.start_capture_async()
            packet_counter = 0
            while True:
                features, packet_info = capture.get_packet(timeout=1)
                if features is not None:
                    self.analyze_packet(features, packet_info)
                    packet_counter += 1
                    if max_packets > 0 and packet_counter >= max_packets:
                        print(f"\n{Colors.YELLOW}[+] {max_packets} paket analiz edildi, durduruluyor...{Colors.ENDC}")
                        break
                if not capture.is_running:
                    break
        except KeyboardInterrupt:
            print(f"\n\n{Colors.YELLOW}[!] Kullanici tarafindan durduruldu{Colors.ENDC}")
        finally:
            capture.stop_capture()

        self.print_statistics()


# =============================
# MENU SISTEMI
# =============================
def show_menu():
    print(f"\n{Colors.BOLD}{Colors.BLUE}{'='*70}{Colors.ENDC}")
    print(f"{Colors.BOLD}{Colors.BLUE}DeepNetGuard - GERCEK ZAMANLI IDS{Colors.ENDC}")
    print(f"{Colors.BOLD}{Colors.BLUE}{'='*70}{Colors.ENDC}\n")
    print(f"{Colors.BOLD}MOD SECIMI:{Colors.ENDC}")
    print(f"  {Colors.GREEN}[1]{Colors.ENDC} Gercek Zamanli Analiz (Paket Kaydi Acik)")
    print(f"  {Colors.GREEN}[2]{Colors.ENDC} Ag Arayuzlerini Listele")
    print(f"  {Colors.GREEN}[3]{Colors.ENDC} Test Modu (100 paket)")
    print(f"  {Colors.YELLOW}[4]{Colors.ENDC} Ayarlari Goster")
    print(f"  {Colors.CYAN}[5]{Colors.ENDC} Paket Kayit Dosyasini Ac")
    print(f"  {Colors.RED}[6]{Colors.ENDC} Cikis")
    choice = input(f"\n{Colors.CYAN}Seciminiz (1-6): {Colors.ENDC}").strip()
    return choice


def select_interface():
    interfaces = PacketCapture.get_available_interfaces()
    if not interfaces:
        print(f"{Colors.RED}[x] Hic ag arayuzu bulunamadi!{Colors.ENDC}")
        return None
    try:
        choice = int(input(f"\n{Colors.CYAN}Arayuz secin (numara): {Colors.ENDC}")) - 1
        if choice < 0 or choice >= len(interfaces):
            print(f"{Colors.RED}[x] Gecersiz secim!{Colors.ENDC}")
            return None
        selected = interfaces[choice]
        print(f"\n{Colors.GREEN}[+] Secilen arayuz: {selected}{Colors.ENDC}")
        return selected
    except ValueError:
        print(f"{Colors.RED}[x] Gecersiz giris!{Colors.ENDC}")
        return None
    except Exception as e:
        print(f"{Colors.RED}[x] Hata: {e}{Colors.ENDC}")
        return None


def show_settings():
    print(f"\n{Colors.CYAN}{'='*70}{Colors.ENDC}")
    print(f"{Colors.BOLD}{Colors.CYAN}MEVCUT AYARLAR{Colors.ENDC}")
    print(f"{Colors.CYAN}{'='*70}{Colors.ENDC}\n")
    print(f"Model           : {MODEL_NAME}")
    print(f"Model Yolu       : {MODEL_PATH}")
    print(f"Risk Esigi       : {RISK_THRESHOLD}")
    print(f"Paket Kayit      : {PACKET_LOG_FILE}")
    print(f"Guvenli Portlar  : {len(SAFE_PORTS)} adet")
    print(f"Multicast IP'ler : {len(MULTICAST_IPS)} adet")
    print(f"Guvenli IP'ler   : {len(KNOWN_SAFE_IPS)} adet\n")


def open_log_file():
    if os.path.exists(PACKET_LOG_FILE):
        print(f"\n{Colors.GREEN}{PACKET_LOG_FILE} dosyasi aciliyor...{Colors.ENDC}")
        if sys.platform == 'win32':
            os.startfile(PACKET_LOG_FILE)
        elif sys.platform == 'darwin':
            os.system(f'open {PACKET_LOG_FILE}')
        else:
            os.system(f'xdg-open {PACKET_LOG_FILE}')
    else:
        print(f"{Colors.YELLOW}[!] Henuz paket kaydi yapilmamis. Once analiz baslatin.{Colors.ENDC}")


# =============================
# ANA FONKSIYON
# =============================
def main():
    # Yonetici kontrolu (Windows)
    try:
        import ctypes
        is_admin = ctypes.windll.shell32.IsUserAnAdmin()
        if not is_admin:
            print(f"\n{Colors.YELLOW}[!] UYARI: Program yonetici olarak calismiyor!{Colors.ENDC}")
            print(f"{Colors.YELLOW}    Paket yakalama basarisiz olabilir.{Colors.ENDC}")
            print(f"{Colors.YELLOW}    Cozum: PowerShell'i 'Yonetici olarak calistir' ile acin{Colors.ENDC}\n")
            input(f"{Colors.CYAN}Devam etmek icin Enter'a basin...{Colors.ENDC}")
    except Exception:
        pass

    try:
        model, scaler, device, input_size, class_names = load_model_and_scaler()

        while True:
            choice = show_menu()

            if choice == '1':
                interface = select_interface()
                if interface:
                    try:
                        max_packets = int(input("  Max paket sayisi (0=sinirsiz) [0]: ") or "0")
                    except ValueError:
                        max_packets = 0
                    analyzer = IDSAnalyzer(model, scaler, device, input_size, class_names,
                                           enable_logging=True)
                    analyzer.run_real_time(interface, max_packets=max_packets)
                input(f"\n{Colors.CYAN}Menuye donmek icin Enter'a basin...{Colors.ENDC}")

            elif choice == '2':
                PacketCapture.get_available_interfaces()
                input(f"\n{Colors.CYAN}Menuye donmek icin Enter'a basin...{Colors.ENDC}")

            elif choice == '3':
                interface = select_interface()
                if interface:
                    print(f"\n{Colors.CYAN}Test modu: 100 paket yakalanacak...{Colors.ENDC}")
                    analyzer = IDSAnalyzer(model, scaler, device, input_size, class_names,
                                           enable_logging=True)
                    analyzer.run_real_time(interface, max_packets=100)
                input(f"\n{Colors.CYAN}Menuye donmek icin Enter'a basin...{Colors.ENDC}")

            elif choice == '4':
                show_settings()
                input(f"\n{Colors.CYAN}Menuye donmek icin Enter'a basin...{Colors.ENDC}")

            elif choice == '5':
                open_log_file()
                input(f"\n{Colors.CYAN}Menuye donmek icin Enter'a basin...{Colors.ENDC}")

            elif choice == '6':
                print(f"\n{Colors.GREEN}Cikis yapiliyor...{Colors.ENDC}\n")
                break

            else:
                print(f"{Colors.RED}[x] Gecersiz secim!{Colors.ENDC}")

    except FileNotFoundError as e:
        print(f"\n{Colors.RED}[x] HATA: {e}{Colors.ENDC}\n")

    except PermissionError:
        print(f"\n{Colors.RED}[x] YETKI HATASI!{Colors.ENDC}")
        print(f"{Colors.YELLOW}Cozum:{Colors.ENDC}")
        print(f"   1. PowerShell'i 'Yonetici olarak calistir' ile acin")
        print(f"   2. Komutu tekrar calistirin: python canli_sistem_npcap.py\n")

    except Exception as e:
        print(f"\n{Colors.RED}[x] Beklenmeyen hata: {e}{Colors.ENDC}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # Scapy'nin Npcap'i kullandigindan emin ol
    try:
        import scapy.arch.windows
        scapy.arch.windows.NPCAP_PATH = r"C:\Windows\System32\Npcap"
    except Exception:
        pass

    main()
