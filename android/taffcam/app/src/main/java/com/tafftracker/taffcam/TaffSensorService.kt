package com.tafftracker.taffcam

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.util.Log
import java.util.concurrent.atomic.AtomicLong

class TaffSensorService : Service(), SensorEventListener {
    private lateinit var sensorManager: SensorManager
    private lateinit var streamer: SensorTcpStreamer
    private val sequence = AtomicLong(0L)
    private var sensorThread: HandlerThread? = null
    private var sensorHandler: Handler? = null
    private var requestedRateHz: Int = DEFAULT_RATE_HZ

    override fun onCreate() {
        super.onCreate()
        sensorManager = getSystemService(Context.SENSOR_SERVICE) as SensorManager
        streamer = SensorTcpStreamer(STREAM_HOST, STREAM_PORT) { text -> logStatus(text) }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            stopSelf()
            return START_NOT_STICKY
        }
        requestedRateHz = intent?.getIntExtra(EXTRA_IMU_RATE_HZ, DEFAULT_RATE_HZ)
            ?.coerceIn(MIN_RATE_HZ, MAX_RATE_HZ)
            ?: DEFAULT_RATE_HZ
        startAsForeground()
        startSensors(requestedRateHz)
        return START_STICKY
    }

    override fun onDestroy() {
        stopSensors()
        streamer.stop()
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onSensorChanged(event: SensorEvent) {
        val valuesCount = minOf(event.values.size, MAX_SENSOR_VALUES)
        val values = FloatArray(MAX_SENSOR_VALUES)
        for (index in 0 until valuesCount) {
            values[index] = event.values[index]
        }
        streamer.offer(
            ImuSensorPacket(
                sequence = sequence.getAndIncrement(),
                timestampNs = event.timestamp,
                sensorType = event.sensor.type,
                accuracy = event.accuracy,
                values = values,
                valuesCount = valuesCount,
            )
        )
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

    private fun startSensors(rateHz: Int) {
        stopSensors()
        sensorThread = HandlerThread("TaffCamSensors").apply { start() }
        sensorHandler = Handler(sensorThread!!.looper)
        streamer.start()
        val samplingPeriodUs = (1_000_000 / rateHz.coerceAtLeast(1)).coerceAtLeast(1000)
        val sensors = buildList {
            sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)?.let { add(it) }
            sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER_UNCALIBRATED)?.let { add(it) }
            sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE)?.let { add(it) }
            sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE_UNCALIBRATED)?.let { add(it) }
            sensorManager.getDefaultSensor(Sensor.TYPE_GRAVITY)?.let { add(it) }
            sensorManager.getDefaultSensor(Sensor.TYPE_LINEAR_ACCELERATION)?.let { add(it) }
            sensorManager.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)?.let { add(it) }
            sensorManager.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)?.let { add(it) }
            sensorManager.getDefaultSensor(Sensor.TYPE_GEOMAGNETIC_ROTATION_VECTOR)?.let { add(it) }
            sensorManager.getDefaultSensor(Sensor.TYPE_MAGNETIC_FIELD)?.let { add(it) }
            sensorManager.getDefaultSensor(Sensor.TYPE_MAGNETIC_FIELD_UNCALIBRATED)?.let { add(it) }
            sensorManager.getDefaultSensor(Sensor.TYPE_POSE_6DOF)?.let { add(it) }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                sensorManager.getDefaultSensor(Sensor.TYPE_HEAD_TRACKER)?.let { add(it) }
            }
        }
        sensors.forEach { sensor ->
            sensorManager.registerListener(this, sensor, samplingPeriodUs, sensorHandler)
        }
        logStatus(
            "Sensors active rate=${rateHz}Hz " +
                "types=${sensors.joinToString { it.stringType ?: it.type.toString() }}"
        )
    }

    private fun stopSensors() {
        try {
            sensorManager.unregisterListener(this)
        } catch (_: Exception) {
        }
        sensorHandler = null
        sensorThread?.quitSafely()
        sensorThread = null
    }

    private fun startAsForeground() {
        createNotificationChannel()
        val notification = Notification.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.presence_online)
            .setContentTitle("TaffCam sensors")
            .setContentText("Streaming motion sensors to TaffTracker")
            .setOngoing(true)
            .build()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(
                NOTIFICATION_ID,
                notification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_CONNECTED_DEVICE
            )
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
    }

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return
        val manager = getSystemService(NotificationManager::class.java)
        if (manager.getNotificationChannel(CHANNEL_ID) != null) return
        manager.createNotificationChannel(
            NotificationChannel(
                CHANNEL_ID,
                "TaffCam sensors",
                NotificationManager.IMPORTANCE_LOW
            )
        )
    }

    private fun logStatus(text: String) {
        Log.i(LOG_TAG, text)
    }

    companion object {
        const val ACTION_START = "com.tafftracker.taffcam.START_SENSORS"
        const val ACTION_STOP = "com.tafftracker.taffcam.STOP_SENSORS"
        const val EXTRA_IMU_RATE_HZ = "imu_rate_hz"
        const val LOG_TAG = "TaffCamSensors"
        const val STREAM_HOST = "127.0.0.1"
        const val STREAM_PORT = 27185
        const val DEFAULT_RATE_HZ = 200
        const val MIN_RATE_HZ = 25
        const val MAX_RATE_HZ = 400
        const val MAX_SENSOR_VALUES = 16
        const val CHANNEL_ID = "taffcam_sensors"
        const val NOTIFICATION_ID = 27185
    }
}
