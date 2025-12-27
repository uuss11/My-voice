import sys
import subprocess
import importlib.util
import time

# ==========================================
# 1. قسم التثبيت التلقائي للمكاتب (Auto-Install)
# ==========================================
def install_and_import(package_name, import_name=None):
    if import_name is None:
        import_name = package_name
    
    if importlib.util.find_spec(import_name) is None:
        print(f"[SETUP] جاري تثبيت المكتبة المفقودة: {package_name}...")
        try:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', package_name])
            print(f"[SETUP] تم تثبيت {package_name} بنجاح.")
        except subprocess.CalledProcessError:
            print(f"[ERROR] فشل تثبيت {package_name}. يرجى التثبيت يدوياً.")
            sys.exit(1)
    else:
        print(f"[SETUP] المكتبة {import_name} موجودة.")

print("--- بدء فحص المكاتب المطلوبة ---")
# نحتاج pyqtgraph للرسومات 3D السريعة و PyQt6 كواجهة خلفية
install_and_import('numpy')
install_and_import('sounddevice')
install_and_import('pyqtgraph')
install_and_import('PyQt6', 'PyQt6') 
print("--- اكتمل الفحص. تشغيل النظام ---")
print("\nسيتم فتح نافذة 3D الآن. ابدأ بالتحدث...")

# ==========================================
# استيراد المكاتب بعد ضمان وجودها
# ==========================================
import numpy as np
import sounddevice as sd
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QTimer
import colorsys

# ==========================================
# إعدادات النظام الصوتية
# ==========================================
FS = 44100       # معدل العينات (Sample Rate)
CHUNK = 2048     # حجم الإطار التحليلي (يفضل قوى الـ 2 لسرعة FFT)

class AudioAnalyzer:
    """كلاس مسؤول عن التقاط الصوت وتحليله في الخلفية"""
    def __init__(self):
        self.current_frame = np.zeros(CHUNK)
        # مخزن مؤقت لآخر قيم التردد لحساب الاستقرار (VAI بسيط)
        self.pitch_history = np.zeros(10)
        self.history_idx = 0
        self.stream = sd.InputStream(
            callback=self.audio_callback,
            blocksize=CHUNK,
            samplerate=FS,
            channels=1
        )
        self.stream.start()

    def audio_callback(self, indata, frames, time_info, status):
        """هذه الدالة تستدعى تلقائياً من المايكروفون عند امتلاء الـ CHUNK"""
        if status:
            print(f"[Audio Warning]: {status}", flush=True)
        # نسخ البيانات وتطبيق نافذة Hanning لتقليل تسرب الطيف
        self.current_frame = indata[:, 0] * np.hanning(len(indata[:, 0]))

    def get_audio_features(self):
        """حساب الميزات الصوتية للإطار الحالي"""
        frame = self.current_frame
        
        # 1. حساب الشدة (RMS Amplitude)
        rms = np.sqrt(np.mean(frame**2))
        
        # 2. تحليل الطيف (FFT)
        fft_spectrum = np.abs(np.fft.rfft(frame))
        freqs = np.fft.rfftfreq(len(frame), 1.0/FS)
        
        # العثور على التردد المسيطر (Pitch تقريبي)
        # نتجاهل الترددات المنخفضة جداً (<60Hz) لأنها غالباً ضوضاء
        start_idx = np.where(freqs > 60)[0][0]
        dominant_idx = np.argmax(fft_spectrum[start_idx:]) + start_idx
        dominant_freq = freqs[dominant_idx]
        
        # 3. حساب مؤشر VAI (مؤشر الانكشاف/التوتر) - نسخة مبسطة
        # يعتمد على عدم استقرار طبقة الصوت (Pitch Jitter)
        self.pitch_history[self.history_idx] = dominant_freq
        self.history_idx = (self.history_idx + 1) % len(self.pitch_history)
        
        pitch_mean = np.mean(self.pitch_history)
        pitch_std = np.std(self.pitch_history)
        
        # إذا كان الانحراف المعياري عالياً نسبة للمتوسط، فهناك توتر
        jitter = pitch_std / (pitch_mean + 1e-6)
        vai_score = np.clip(jitter * 20, 0, 1) # تقنين بين 0 و 1

        # حساب طاقة الترددات المنخفضة (للتأثير البصري)
        bass_energy = np.mean(fft_spectrum[start_idx:start_idx+50]) # أول 50 نطاق ترددي تقريباً

        return dominant_freq, rms, vai_score, bass_energy

# ==========================================
# واجهة العرض ثلاثية الأبعاد (Visualizer)
# ==========================================
class Visualizer3D(gl.GLViewWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('شبكة الألوان الصوتية - VAI Detector 3D')
        self.setGeometry(100, 100, 800, 600)
        self.setCameraPosition(distance=5, elevation=20) # ضبط زاوية الكاميرا
        self.setBackgroundColor('k') # خلفية سوداء

        # إنشاء هندسة الكرة الأساسية
        # rows, cols تحدد كثافة الشبكة
        md = pg.MeshData.sphere(rows=30, cols=40, radius=1.5)
        self.base_vertices = md.vertexes() # نحفظ الشكل الأصلي
        
        # إعداد عنصر الشبكة (Mesh Item)
        # drawEdges=True, drawFaces=False يجعلها شبكة خيطية
        self.mesh_item = gl.GLMeshItem(
            meshdata=md, 
            smooth=False, 
            drawEdges=True, 
            drawFaces=False,
            edgeColor=(1, 1, 1, 1), # لون مبدئي أبيض
            shader='balloon' # تظليل بسيط
        )
        self.addItem(self.mesh_item)

        # تهيئة محلل الصوت
        self.analyzer = AudioAnalyzer()

        # إعداد مؤقت لتحديث الرسم (FPS)
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_visualization)
        self.timer.start(30) # تحديث كل 30ms (حوالي 33 FPS)

    def hsv_to_rgba(self, h, s, v, a=1.0):
        """دالة مساعدة لتحويل HSV إلى RGBA"""
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        return (r, g, b, a)

    def update_visualization(self):
        """الحلقة الرئيسية لتحديث الرسم بناء على الصوت"""
        # جلب البيانات الصوتية
        freq, rms, vai, bass = self.analyzer.get_audio_features()
        
        # ----- 1. تحديث اللون (Mapping) -----
        # التردد يحدد التدرج اللوني (Hue). لوغاريتمي ليتناسب مع السمع البشري
        # 100Hz -> Hue ~0.8 (قرمزي/أحمر), 2000Hz -> Hue ~0.3 (أخضر/أزرق)
        hue = np.clip(1.0 - np.log10(freq + 1)/3.5, 0.0, 1.0)
        
        # الشدة تحدد السطوع (Brightness/Value)
        val = np.clip(rms * 5, 0.3, 1.0) 

        # مؤشر VAI يحدد التشبع (Saturation)
        # توتر عالي (VAI مرتفع) -> تشبع قليل (لون باهت يميل للأبيض/الرمادي)
        # توتر منخفض (VAI منخفض) -> تشبع عالي (ألوان زاهية)
        sat = 1.0 - (vai * 0.8)

        # إذا كان VAI مرتفعاً جداً، اجعل اللون يميل للأحمر الساطع التحذيري
        if vai > 0.6:
             hue = 0.0 # أحمر
             sat = 1.0 - vai*0.2 # تشبع عالي
             val = 1.0 # سطوع أقصى

        edge_color = self.hsv_to_rgba(hue, sat, val, 1.0)
        self.mesh_item.setEdgeColor(edge_color)

        # ----- 2. تحديث الشكل (Deformation) -----
        # ننسخ القمم الأصلية للتعديل عليها
        verts = self.base_vertices.copy()
        
        # تأثير الـ Bass: تمدد على المحور Z
        z_scale = 1.0 + (bass * 0.05)
        verts[:, 2] *= z_scale

        # تأثير الشدة العامة: تكبير حجم الكرة الكلي
        overall_scale = 1.0 + (rms * 0.5)
        verts *= overall_scale

        # تأثير VAI (التوتر): إضافة اهتزاز عشوائي (Jitter/Noise) للقمم
        if vai > 0.3:
            noise_amount = vai * 0.1
            noise = np.random.normal(0, noise_amount, verts.shape)
            verts += noise

        # تطبيق التعديلات على الشبكة
        self.mesh_item.setMeshData(vertexes=verts)

        # تدوير بطيء للكاميرا لإضفاء حيوية
        self.opts['azimuth'] += 0.1
        self.update()

# ==========================================
# نقطة البداية
# ==========================================
if __name__ == '__main__':
    # يجب إنشاء تطبيق Qt أولاً
    app = QApplication(sys.argv)
    
    # إنشاء وتشغيل نافذة العرض
    visualizer = Visualizer3D()
    visualizer.show()
    
    # بدء حلقة أحداث التطبيق
    try:
        sys.exit(app.exec())
    except KeyboardInterrupt:
        print("إغلاق النظام...")
        visualizer.analyzer.stream.stop()
        visualizer.analyzer.stream.close()
