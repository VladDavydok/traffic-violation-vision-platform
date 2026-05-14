import carla
import numpy as np
import cv2
import zmq
import json

# ================= НАЛАШТУВАННЯ =================
CARLA_HOST = '127.0.0.1'  # або 'localhost'
CARLA_PORT = 2000

# Налаштування камери (Спеціально для ALPR)
CAM_WIDTH = 1920
CAM_HEIGHT = 1080
# Зменшуємо FOV з 90 до 60! Це дасть "ефект бінокля" і номери будуть займати більше пікселів
CAM_FOV = 80
FPS = 30

ZMQ_PUB_ADDRESS = "tcp://0.0.0.0:5555"
# ================================================


class EdgeSensorNode:
    def __init__(self):
        self.client = carla.Client(CARLA_HOST, CARLA_PORT)
        self.client.set_timeout(10.0)
        self.world = self.client.get_world()
        self.bp_lib = self.world.get_blueprint_library()

        self.zmq_context = zmq.Context()
        self.zmq_socket = self.zmq_context.socket(zmq.PUB)
        self.zmq_socket.bind(ZMQ_PUB_ADDRESS)

        self.vehicle = None
        self.camera = None

        # Матриця різкості (Sharpening Kernel) для покращення читабельності тексту
        self.sharpen_kernel = np.array([[0, -1, 0],
                                        [-1, 5, -1],
                                        [0, -1, 0]])

    def enable_synchronous_mode(self):
        """Вмикаємо синхронний режим для ідеальної чіткості кадрів без роздвоєння"""
        self.original_settings = self.world.get_settings()
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 1.0 / FPS
        self.world.apply_settings(settings)
        print("Синхронний режим УВІМКНЕНО.")

    def disable_synchronous_mode(self):
        """Обов'язково повертаємо налаштування при виході, інакше CARLA зависне"""
        if hasattr(self, 'original_settings'):
            self.world.apply_settings(self.original_settings)
            print("Синхронний режим ВИМКНЕНО.")

    def get_spawn_transform(self):
        x = 80.5
        y = 28.37
        z = 0.1
        pitch = 0.0
        yaw = 0.0
        roll = 0.0
        return carla.Transform(carla.Location(x=x, y=y, z=z), carla.Rotation(pitch=pitch, yaw=yaw, roll=roll))

    def setup_bus_and_camera(self):
        bus_bp = self.bp_lib.find('vehicle.mitsubishi.fusorosa')
        bus_bp.set_attribute('role_name', 'hero')

        spawn_point = self.get_spawn_transform()
        self.vehicle = self.world.spawn_actor(bus_bp, spawn_point)
        self.vehicle.set_autopilot(False)
        # self.vehicle.apply_control(carla.VehicleControl(hand_brake=True))

        cam_bp = self.bp_lib.find('sensor.camera.rgb')
        cam_bp.set_attribute('image_size_x', str(CAM_WIDTH))
        cam_bp.set_attribute('image_size_y', str(CAM_HEIGHT))
        # Залишаємо зум! (FOV 60)
        cam_bp.set_attribute('fov', str(CAM_FOV))
        cam_bp.set_attribute('sensor_tick', str(1.0 / FPS))

        # --- НАЛАШТУВАННЯ ДЛЯ ALPR ---
        # Вимикаємо розмиття в русі (найголовніше для номерів!)
        cam_bp.set_attribute('motion_blur_intensity', '0.0')
        cam_bp.set_attribute('motion_blur_max_distortion', '0.0')

        # Повертаємо Автоекспозицію, щоб рушій сам підбирав світло
        cam_bp.set_attribute('exposure_mode', 'histogram')
        # Трохи підвищуємо різкість базового рендеру
        cam_bp.set_attribute('enable_postprocess_effects', 'True')
        # --- Прибираємо всі джерела шуму/розмиття ---
        # ← за замовч. 1.0! Це і є розмиття
        cam_bp.set_attribute('blur_amount', '0.0')
        cam_bp.set_attribute('blur_radius', '0.0')
#        cam_bp.set_attribute('lens_flare_intensity', '0.0')
        cam_bp.set_attribute('chromatic_aberration_intensity', '0.0')
        cam_bp.set_attribute('chromatic_aberration_offset', '0.0')

        # --- Motion blur вже є у вас, але перевірте ---
        cam_bp.set_attribute('motion_blur_min_object_screen_size', '0.0')

        # --- Лінзові ефекти ---
        cam_bp.set_attribute('lens_circle_multiplier', '0.0')
        cam_bp.set_attribute('lens_circle_falloff',
                             '0.0')   # ← за замовч. 5.0!
        cam_bp.set_attribute('lens_k', '0.0')
        cam_bp.set_attribute('lens_kcube', '0.0')
        cam_bp.set_attribute('lens_x_size', '0.0')
        cam_bp.set_attribute('lens_y_size', '0.0')
        # -----------------------------

        # Опускаємо камеру трохи нижче і нахиляємо вниз, щоб дивитись на бампери з номерами
        cam_transform = carla.Transform(
            carla.Location(x=3.5, y=0.0, z=3.0),
            carla.Rotation(pitch=-1.0)
        )

        self.camera = self.world.spawn_actor(
            cam_bp, cam_transform, attach_to=self.vehicle)
        self.camera.listen(lambda image: self.process_image(image))
        print("Камера успішно запущена.")

    def process_image(self, image):
        array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
        array = np.reshape(array, (image.height, image.width, 4))
        frame_bgr = array[:, :, :3]

        # Застосовуємо легкий і швидкий фільтр різкості
        frame_sharpened = cv2.filter2D(frame_bgr, -1, self.sharpen_kernel)

        loc = self.vehicle.get_location()
        rot = self.vehicle.get_transform().rotation
        meta = {
            "carla_world_x": float(loc.x),
            "carla_world_y": float(loc.y),
            "carla_world_z": float(loc.z),
            "yaw": float(rot.yaw),
            "frame": int(image.frame),
            "timestamp": float(image.timestamp),
        }

        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 95]
        _, buffer = cv2.imencode('.jpg', frame_sharpened, encode_param)
        self.zmq_socket.send_multipart([
            buffer.tobytes(),
            json.dumps(meta).encode("utf-8"),
        ])

    def cleanup(self):
        print("\nВидалення акторів та очищення...")
        self.disable_synchronous_mode()
        if self.camera is not None:
            self.camera.stop()
            self.camera.destroy()
        if self.vehicle is not None:
            self.vehicle.destroy()
        self.zmq_socket.close()
        self.zmq_context.term()
        print("Готово.")

    def run(self):
        try:
            self.setup_bus_and_camera()
            self.enable_synchronous_mode()

            # В синхронному режимі ми маємо самі "штовхати" час уперед
            while True:
                self.world.tick()

        except KeyboardInterrupt:
            self.cleanup()
        except Exception as e:
            print(f"Помилка: {e}")
            self.cleanup()


if __name__ == '__main__':
    node = EdgeSensorNode()
    node.run()
