package com.tafftracker.taffcam

import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.text.InputType
import android.util.Log
import android.view.Gravity
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.core.content.ContextCompat
import com.tafftracker.taffcam.rtc.RtcModePreference
import com.tafftracker.taffcam.rtc.RtcStatusSnapshot
import java.lang.ref.WeakReference

class MainActivity : Activity() {
    private lateinit var statusView: TextView
    private lateinit var rtcStatusView: TextView
    private lateinit var modeButton: Button
    private lateinit var lensButton: Button
    private lateinit var controller: TaffCamController
    private lateinit var rtcController: RtcSessionController
    private var resumed = false
    private var resumeRtcOnStart = false
    private var pendingCommand: String? = null
    private val commandGeneration = PendingCommand()
    private var postedCommand: Runnable? = null
    private val commandReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            handleCommandIntent(intent)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        activeActivity = WeakReference(this)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        controller = TaffCamController(this) { text -> runOnUiThread { appendStatus(text) } }
        rtcController = RtcSessionController(
            context = this,
            cameraController = controller,
            onStatus = { snapshot -> runOnUiThread { renderRtcStatus(snapshot) } },
            onLog = { text -> runOnUiThread { appendStatus(text) } }
        )
        setContentView(buildUi())
        resumeRtcOnStart = savedInstanceState?.getBoolean(STATE_RESUME_RTC) ?: false
        renderRtcStatus(
            RtcStatusSnapshot(
                state = "idle",
                paired = rtcController.hasPairing(),
                lensId = rtcController.getPreferredLensId()
            )
        )
        val commandFilter = IntentFilter().apply {
            addAction(ACTION_START)
            addAction(ACTION_STOP)
        }
        ContextCompat.registerReceiver(
            this, commandReceiver, commandFilter, ContextCompat.RECEIVER_NOT_EXPORTED
        )

        if (
            intent?.action == TaffSensorService.ACTION_START ||
            intent?.action == TaffSensorService.ACTION_STOP ||
            intent?.getBooleanExtra(EXTRA_SENSOR_ONLY, false) == true
        ) {
            handleCommandIntent(intent)
        } else if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            appendStatus("Camera permission granted.")
            // A recreated activity gets its old launch intent again, which would end the session that onStart restores.
            if (!resumeRtcOnStart) handleCommandIntent(intent)
        } else {
            requestPermissions(arrayOf(Manifest.permission.CAMERA), CAMERA_REQUEST)
        }
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == CAMERA_REQUEST && grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) {
            appendStatus("Camera permission granted.")
            handleCommandIntent(intent)
        } else {
            appendStatus("Camera permission denied.")
        }
    }

    override fun onStart() {
        super.onStart()
        if (!resumeRtcOnStart) return
        resumeRtcOnStart = false
        if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            rtcController.connectPaired()
        }
    }

    // Runs after onStop from API 28 on and before it on older versions.
    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putBoolean(STATE_RESUME_RTC, resumeRtcOnStart || rtcController.canResume)
    }

    override fun onResume() {
        super.onResume()
        resumed = true
        runPendingCommand()
    }

    override fun onPause() {
        resumed = false
        super.onPause()
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (hasFocus) {
            Log.i(LOG_TAG, "Window focused.")
            resumed = true
            runPendingCommand()
        }
    }

    override fun onNewIntent(intent: Intent?) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleCommandIntent(intent)
    }

    override fun onStop() {
        cancelPendingCommand()
        resumeRtcOnStart = !isFinishing && rtcController.canResume
        rtcController.stop("activity stopped", notifyPc = !resumeRtcOnStart)
        controller.stop()
        super.onStop()
    }

    override fun onDestroy() {
        cancelPendingCommand()
        if (activeActivity?.get() === this) activeActivity = null
        try {
            unregisterReceiver(commandReceiver)
        } catch (_: IllegalArgumentException) {
        }
        rtcController.close()
        controller.close()
        super.onDestroy()
    }

    private fun buildUi(): LinearLayout {
        rtcStatusView = TextView(this).apply {
            textSize = 12f
            setTextIsSelectable(true)
            setPadding(0, 0, 0, 12)
            text = "RTC: idle | paired=no"
        }

        statusView = TextView(this).apply {
            textSize = 13f
            setTextIsSelectable(true)
            text = "TaffCam idle.\n"
        }

        val startButton = Button(this).apply {
            text = "Start 640x480"
            setOnClickListener {
                cancelPendingCommand()
                rtcController.stop("legacy start")
                if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                    controller.start()
                } else {
                    requestPermissions(arrayOf(Manifest.permission.CAMERA), CAMERA_REQUEST)
                }
            }
        }

        val stopButton = Button(this).apply {
            text = "Stop"
            setOnClickListener {
                cancelPendingCommand()
                rtcController.stop("user stop")
                controller.stop()
            }
        }

        val capsButton = Button(this).apply {
            text = "Capabilities"
            setOnClickListener { showCapabilities() }
        }

        val buttons = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            addView(startButton, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
            addView(stopButton, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
            addView(capsButton, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        }

        val pairButton = Button(this).apply {
            text = "Pair QR"
            setOnClickListener {
                if (ensureCameraPermission()) {
                    showPairDialog()
                }
            }
        }

        val connectButton = Button(this).apply {
            text = "Connect"
            setOnClickListener {
                if (ensureCameraPermission()) {
                    rtcController.connectPaired()
                }
            }
        }

        modeButton = Button(this).apply {
            text = rtcController.getModePreference().label
            setOnClickListener {
                val next = if (rtcController.getModePreference() == RtcModePreference.AUTO) {
                    RtcModePreference.PREFER_720P
                } else {
                    RtcModePreference.AUTO
                }
                rtcController.setModePreference(next)
                text = next.label
                appendStatus("RTC mode preference: ${next.label}")
            }
        }

        val rtcRow1 = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            addView(pairButton, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
            addView(connectButton, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
            addView(modeButton, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        }

        lensButton = Button(this).apply {
            text = formatLensLabel(rtcController.getPreferredLensId())
            setOnClickListener { showLensPicker() }
        }

        val retestButton = Button(this).apply {
            text = "Re-test"
            setOnClickListener { rtcController.retestCapabilities() }
        }

        val forgetButton = Button(this).apply {
            text = "Forget PC"
            setOnClickListener { confirmForgetPairing() }
        }

        val rtcRow2 = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            addView(lensButton, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
            addView(retestButton, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
            addView(forgetButton, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        }

        val scroll = ScrollView(this).apply {
            addView(statusView)
        }

        return LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(24, 24, 24, 24)
            addView(buttons, LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT)
            addView(rtcRow1, LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT)
            addView(rtcRow2, LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT)
            addView(rtcStatusView, LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT)
            addView(scroll, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f))
        }
    }

    private fun ensureCameraPermission(): Boolean {
        if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            return true
        }
        requestPermissions(arrayOf(Manifest.permission.CAMERA), CAMERA_REQUEST)
        return false
    }

    private fun showPairDialog() {
        val input = EditText(this).apply {
            hint = "Paste pairing QR JSON"
            inputType = InputType.TYPE_CLASS_TEXT or
                InputType.TYPE_TEXT_FLAG_MULTI_LINE or
                InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
            maxLines = 6
        }
        AlertDialog.Builder(this)
            .setTitle("Pair PC")
            .setView(input)
            .setPositiveButton("Pair") { _, _ ->
                val raw = input.text?.toString().orEmpty()
                input.setText("")
                if (raw.isNotBlank()) {
                    rtcController.startPairing(raw)
                }
            }
            .setNegativeButton("Cancel") { _, _ ->
                input.setText("")
            }
            .show()
    }

    private fun showLensPicker() {
        val lenses = rtcController.availableLensIds()
        val labels = arrayOf("Lens: Auto") + lenses.map { "Lens: $it" }
        AlertDialog.Builder(this)
            .setTitle("Select Camera Lens")
            .setItems(labels) { _, which ->
                val chosen = if (which == 0) null else lenses[which - 1]
                rtcController.setPreferredLensId(chosen)
                lensButton.text = formatLensLabel(chosen)
            }
            .show()
    }

    private fun confirmForgetPairing() {
        AlertDialog.Builder(this)
            .setTitle("Forget paired PC?")
            .setMessage("Clears the saved server pin and deletes this phone's pairing key.")
            .setPositiveButton("Forget") { _, _ -> rtcController.forgetPhone() }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun formatLensLabel(lensId: String?): String =
        if (lensId.isNullOrBlank()) "Lens: Auto" else "Lens: $lensId"

    private fun renderRtcStatus(snapshot: RtcStatusSnapshot) {
        rtcStatusView.text = snapshot.formatSummary()
        modeButton.text = rtcController.getModePreference().label
        lensButton.text = formatLensLabel(rtcController.getPreferredLensId())
    }

    private fun showCapabilities() {
        val text = controller.describeCapabilities()
        appendStatus(text)
    }

    fun handleCommandIntent(intent: Intent?) {
        if (intent == null) {
            return
        }
        if (
            intent.action == TaffSensorService.ACTION_START ||
            intent.action == TaffSensorService.ACTION_STOP ||
            intent.getBooleanExtra(EXTRA_SENSOR_ONLY, false)
        ) {
            startTaffSensorService(intent)
            if (intent.getBooleanExtra(EXTRA_SENSOR_ONLY, false)) {
                return
            }
        }
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            return
        }
        Log.i(LOG_TAG, "Command intent action=${intent.action}")
        when {
            intent.hasExtra(EXTRA_QR_PAYLOAD) -> {
                val qr = intent.getStringExtra(EXTRA_QR_PAYLOAD).orEmpty()
                intent.removeExtra(EXTRA_QR_PAYLOAD)
                if (qr.isNotBlank()) {
                    rtcController.startPairing(qr)
                }
            }
            intent.action == ACTION_START || intent.getBooleanExtra(EXTRA_START, false) -> {
                pendingCommand = COMMAND_START
                runPendingCommand()
            }
            intent.action == ACTION_STOP || intent.getBooleanExtra(EXTRA_STOP, false) -> {
                pendingCommand = COMMAND_STOP
                runPendingCommand()
            }
        }
    }

    private fun runPendingCommand() {
        val command = pendingCommand ?: return
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            Log.i(LOG_TAG, "Deferring command=$command until camera permission is granted")
            return
        }
        val launchIntent = intent
        cancelPendingCommand()
        val delayMs = if (resumed) 0L else 750L
        if (!resumed) Log.i(LOG_TAG, "Running command=$command after foreground delay")
        val task = commandGeneration.schedule {
            postedCommand = null
            when (command) {
                COMMAND_START -> {
                    appendStatus("ADB start command.")
                    resumeRtcOnStart = false
                    rtcController.stop("legacy start")
                    controller.applyLaunchIntent(launchIntent)
                    controller.start()
                }
                COMMAND_STOP -> {
                    appendStatus("ADB stop command.")
                    resumeRtcOnStart = false
                    rtcController.stop("user stop")
                    controller.stop()
                }
            }
        }
        postedCommand = task
        statusView.postDelayed(task, delayMs)
    }

    private fun cancelPendingCommand() {
        pendingCommand = null
        commandGeneration.cancel()
        postedCommand?.let { statusView.removeCallbacks(it) }
        postedCommand = null
    }

    private fun appendStatus(text: String) {
        statusView.append(text.trimEnd() + "\n")
        Log.i(LOG_TAG, text.trimEnd())
    }

    private fun startTaffSensorService(source: Intent) {
        val serviceIntent = Intent(this, TaffSensorService::class.java).apply {
            action = if (source.action == TaffSensorService.ACTION_STOP) {
                TaffSensorService.ACTION_STOP
            } else {
                TaffSensorService.ACTION_START
            }
            source.extras?.let { putExtras(it) }
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            startForegroundService(serviceIntent)
        } else {
            startService(serviceIntent)
        }
        appendStatus("Sensor service command: ${serviceIntent.action}")
    }

    companion object {
        const val CAMERA_REQUEST = 1001
        const val ACTION_START = "com.tafftracker.taffcam.START"
        const val ACTION_STOP = "com.tafftracker.taffcam.STOP"
        const val EXTRA_START = "taff_start"
        const val EXTRA_STOP = "taff_stop"
        const val EXTRA_QR_PAYLOAD = "taff_qr_payload"
        const val EXTRA_SENSOR_ONLY = "sensor_only"
        const val COMMAND_START = "start"
        const val COMMAND_STOP = "stop"
        private const val STATE_RESUME_RTC = "resume_rtc"
        const val LOG_TAG = "TaffCam"
        var activeActivity: WeakReference<MainActivity>? = null
    }
}
