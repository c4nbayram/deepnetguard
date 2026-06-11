"""
Npcap kullanarak gerçek ağ trafiğini yakalayan modül
"""
import scapy.all as scapy
from scapy.layers.inet import IP, TCP, UDP, ICMP
from scapy.layers.l2 import Ether
import numpy as np
import threading
import queue
import time
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')


class PacketCapture:
    """Gerçek ağ paketlerini yakalar ve özellik vektörüne dönüştürür"""
    
    def __init__(self, interface=None):
        self.interface = interface
        self.packet_queue = queue.Queue(maxsize=1000)
        self.capture_thread = None
        self.is_running = False
        self.packet_count = 0
        
        # Bağlantı takibi için
        self.connections = defaultdict(lambda: {
            'packets': 0,
            'bytes': 0,
            'start_time': time.time(),
            'flags': set()
        })
    
    @staticmethod
    def get_available_interfaces():
        """Kullanılabilir ağ arayüzlerini listele"""
        try:
            interfaces = scapy.get_if_list()
            print("\n📡 Kullanılabilir Ağ Arayüzleri:")
            print("="*60)
            
            for idx, iface in enumerate(interfaces, 1):
                try:
                    # Arayüz bilgilerini al
                    ip = scapy.get_if_addr(iface)
                    print(f"[{idx}] {iface}")
                    print(f"    IP: {ip}")
                except:
                    print(f"[{idx}] {iface}")
                print()
            
            return interfaces
        except Exception as e:
            print(f"❌ Arayüz listesi alınamadı: {e}")
            return []
    
    def extract_features(self, packet):
        """
        Paketten 41 özellik çıkarır (NSL-KDD formatına uygun).
        NOT: Tek paketten NSL-KDD akış (flow) özelliklerinin tamamı birebir
        türetilemez; bu çıkarım canlı demo amaçlı basitleştirilmiş bir
        yaklaşımdır. Model ve scaler 41 özellik beklediği için vektör
        uzunluğu 41 olmalıdır.
        """
        features = np.zeros(41)
        
        try:
            # Temel özellikler
            if IP in packet:
                ip_layer = packet[IP]
                
                # Duration (simüle - gerçek uygulamada connection tracking gerekir)
                features[0] = 0  # duration
                
                # Protocol type (1=TCP, 2=UDP, 3=ICMP)
                if TCP in packet:
                    features[1] = 1
                    tcp_layer = packet[TCP]
                    features[3] = tcp_layer.sport  # src_port
                    features[4] = tcp_layer.dport  # dst_port
                    
                    # TCP flags
                    flags = tcp_layer.flags
                    if 'S' in str(flags):
                        features[6] = 1  # SYN flag
                    if 'F' in str(flags):
                        features[7] = 1  # FIN flag
                    
                elif UDP in packet:
                    features[1] = 2
                    udp_layer = packet[UDP]
                    features[3] = udp_layer.sport
                    features[4] = udp_layer.dport
                    
                elif ICMP in packet:
                    features[1] = 3
                
                # Service (port bazlı basitleştirilmiş)
                dst_port = features[4]
                if dst_port == 80:
                    features[2] = 1  # http
                elif dst_port == 443:
                    features[2] = 2  # https
                elif dst_port == 22:
                    features[2] = 3  # ssh
                elif dst_port == 21:
                    features[2] = 4  # ftp
                elif dst_port == 53:
                    features[2] = 5  # dns
                else:
                    features[2] = 0  # other
                
                # Bytes
                features[5] = len(packet)  # src_bytes
                features[6] = 0  # dst_bytes (yanıt paketinde hesaplanır)
                
                # Land attack (kaynak ve hedef aynı mı?)
                if hasattr(ip_layer, 'src') and hasattr(ip_layer, 'dst'):
                    features[7] = 1 if ip_layer.src == ip_layer.dst else 0
                
                # Wrong fragment
                if ip_layer.flags == 'MF' or ip_layer.frag > 0:
                    features[8] = 1
                
                # TTL
                features[9] = ip_layer.ttl if hasattr(ip_layer, 'ttl') else 64
                
                # Packet count features (basitleştirilmiş)
                features[10] = 1  # count
                features[11] = 1  # srv_count
                
                # Connection state features (simüle)
                connection_key = (ip_layer.src, ip_layer.dst, features[4])
                conn_data = self.connections[connection_key]
                conn_data['packets'] += 1
                conn_data['bytes'] += len(packet)
                
                features[22] = min(conn_data['packets'], 255)  # count
                features[23] = min(len(self.connections), 255)  # srv_count
                
                # Rate features (basit hesaplama)
                elapsed = time.time() - conn_data['start_time']
                if elapsed > 0:
                    features[24] = min(conn_data['packets'] / elapsed, 1.0)  # serror_rate
                
                # Same srv rate (basitleştirilmiş)
                features[28] = 1.0  # same_srv_rate
                
                # Host-based features (basitleştirilmiş)
                features[31] = min(len(self.connections), 255)  # dst_host_count
                features[32] = features[31]  # dst_host_srv_count
                
                # Diğer özellikler (varsayılan değerler)
                for i in range(33, 41):
                    if features[i] == 0:
                        features[i] = 0.0
                
            else:
                # IP olmayan paketler için varsayılan değerler
                features[5] = len(packet)
        
        except Exception as e:
            print(f"⚠️  Özellik çıkarma hatası: {e}")
        
        return features
    
    def packet_handler(self, packet):
        """Her paket için çağrılan handler"""
        try:
            self.packet_count += 1
            
            # Sadece IP paketlerini işle
            if IP in packet:
                features = self.extract_features(packet)
                
                # Paket bilgilerini oluştur
                packet_info = {
                    'protocol': 'TCP' if TCP in packet else ('UDP' if UDP in packet else 'ICMP'),
                    'src_ip': packet[IP].src if IP in packet else 'unknown',
                    'dst_ip': packet[IP].dst if IP in packet else 'unknown',
                    'src_port': int(features[3]),
                    'dst_port': int(features[4]),
                    'size': int(features[5]),
                    'ttl': int(features[9]),
                    'true_label': 'unknown',  # Gerçek sistemde bilinmez
                    'attack_type': None
                }
                
                # Queue'ya ekle (doluysa eski paketleri at)
                try:
                    self.packet_queue.put((features, packet_info), block=False)
                except queue.Full:
                    try:
                        self.packet_queue.get_nowait()
                        self.packet_queue.put((features, packet_info), block=False)
                    except:
                        pass
                        
        except Exception as e:
            print(f"⚠️  Paket işleme hatası: {e}")
    
    def start_capture(self, packet_count=0, timeout=None):
        """Paket yakalamayı başlat"""
        self.is_running = True
        
        print(f"\n📡 Paket yakalama başlatılıyor...")
        print(f"   Arayüz: {self.interface}")
        print(f"   Paket Sayısı: {'Sınırsız' if packet_count == 0 else packet_count}")
        print(f"   Timeout: {timeout if timeout else 'Yok'}")
        print(f"\n🔍 Paketler yakalanıyor... (Durdurmak için Ctrl+C)\n")
        
        try:
            scapy.sniff(
                iface=self.interface,
                prn=self.packet_handler,
                store=False,
                count=packet_count if packet_count > 0 else 0,
                timeout=timeout,
                stop_filter=lambda x: not self.is_running
            )
        except PermissionError:
            print("\n❌ HATA: Yönetici izni gerekiyor!")
            print("💡 Çözüm: Python'u yönetici olarak çalıştırın:")
            print("   - Windows: PowerShell'i 'Yönetici olarak çalıştır'")
            print("   - Linux: sudo python3 canli_sistem.py")
            raise
        except Exception as e:
            print(f"\n❌ Yakalama hatası: {e}")
            raise
    
    def start_capture_async(self):
        """Paket yakalamayı ayrı thread'de başlat"""
        self.capture_thread = threading.Thread(target=self.start_capture)
        self.capture_thread.daemon = True
        self.capture_thread.start()
    
    def stop_capture(self):
        """Paket yakalamayı durdur"""
        self.is_running = False
        if self.capture_thread:
            self.capture_thread.join(timeout=2)
    
    def get_packet(self, timeout=1):
        """Queue'dan paket al"""
        try:
            return self.packet_queue.get(timeout=timeout)
        except queue.Empty:
            return None, None
    
    def get_statistics(self):
        """Yakalama istatistikleri"""
        return {
            'total_packets': self.packet_count,
            'queue_size': self.packet_queue.qsize(),
            'connections': len(self.connections)
        }


def test_capture():
    """Test fonksiyonu"""
    print("\n" + "="*60)
    print("🧪 NPCAP PAKET YAKALAMA TESTİ")
    print("="*60)
    
    # Arayüzleri listele
    interfaces = PacketCapture.get_available_interfaces()
    
    if not interfaces:
        print("❌ Hiç ağ arayüzü bulunamadı!")
        return
    
    # Kullanıcıdan arayüz seçimi
    try:
        choice = int(input("Arayüz seçin (numara): ")) - 1
        if choice < 0 or choice >= len(interfaces):
            print("❌ Geçersiz seçim!")
            return
        
        selected_interface = interfaces[choice]
        print(f"\n✅ Seçilen arayüz: {selected_interface}")
        
    except ValueError:
        print("❌ Geçersiz giriş!")
        return
    
    # Yakalama başlat
    capture = PacketCapture(interface=selected_interface)
    
    try:
        print("\n📊 10 paket yakalanacak...")
        capture.start_capture(packet_count=10)
        
        print("\n✅ Test tamamlandı!")
        print(f"📈 İstatistikler: {capture.get_statistics()}")
        
    except KeyboardInterrupt:
        print("\n\n🛑 Kullanıcı tarafından durduruldu")
        capture.stop_capture()
    except Exception as e:
        print(f"\n❌ Test hatası: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # Scapy'nin Npcap'i kullandığından emin ol
    try:
        import scapy.arch.windows
        scapy.arch.windows.NPCAP_PATH = r"C:\Windows\System32\Npcap"
    except:
        pass
    
    test_capture()