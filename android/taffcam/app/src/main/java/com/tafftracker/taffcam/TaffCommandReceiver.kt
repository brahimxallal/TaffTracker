package com.tafftracker.taffcam

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.os.Build
import android.util.Log

class TaffCommandReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context?, intent: Intent?) {
        if (
            intent?.action == TaffSensorService.ACTION_START ||
            intent?.action == TaffSensorService.ACTION_STOP ||
            intent?.getBooleanExtra(MainActivity.EXTRA_SENSOR_ONLY, false) == true
        ) {
            context?.startTaffSensorService(intent)
            return
        }
        val activity = MainActivity.activeActivity?.get()
        Log.i(MainActivity.LOG_TAG, "Receiver action=${intent?.action} active=${activity != null}")
        if (activity == null) return
        activity.runOnUiThread { activity.handleCommandIntent(intent) }
    }

    private fun Context.startTaffSensorService(source: Intent?) {
        val serviceIntent = Intent(this, TaffSensorService::class.java).apply {
            action = if (source?.action == TaffSensorService.ACTION_STOP) {
                TaffSensorService.ACTION_STOP
            } else {
                TaffSensorService.ACTION_START
            }
            source?.extras?.let { putExtras(it) }
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            startForegroundService(serviceIntent)
        } else {
            startService(serviceIntent)
        }
    }
}
