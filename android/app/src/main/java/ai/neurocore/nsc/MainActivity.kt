package ai.neurocore.nsc

import android.os.Bundle
import android.widget.Button
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import brainflow.BoardIds
import brainflow.BoardShim
import brainflow.BrainFlowInputParams
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors

/**
 * NSC 0.1.0 Android skeleton (source-complete, not build-verified in this sandbox).
 *
 * Demonstrates BrainFlow Synthetic Board acquisition using the official BrainFlow Java API.
 * The Synthetic Board generates software data (NO real EEG / NO hardware).
 *
 * This is a research prototype: not a medical device, no thought/emotion decoding.
 */
class MainActivity : AppCompatActivity() {

    private val executor = Executors.newSingleThreadExecutor()

    @Volatile private var board: BoardShim? = null
    @Volatile private var isRunning: Boolean = false

    private lateinit var statusText: TextView
    private lateinit var dataText: TextView
    private lateinit var startButton: Button
    private lateinit var stopButton: Button
    private lateinit var refreshButton: Button

    private val boardId: Int = BoardIds.SYNTHETIC_BOARD.code

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        statusText = findViewById(R.id.statusText)
        dataText = findViewById(R.id.dataText)
        startButton = findViewById(R.id.startButton)
        stopButton = findViewById(R.id.stopButton)
        refreshButton = findViewById(R.id.refreshButton)

        startButton.setOnClickListener { startSynthetic() }
        stopButton.setOnClickListener { stopSynthetic() }
        refreshButton.setOnClickListener { refreshSnapshot() }

        renderStatus("idle", "Ready. Synthetic Board only (no hardware).")
    }

    private fun startSynthetic() {
        if (isRunning) {
            renderStatus("running", "Already running.")
            return
        }
        renderStatus("starting", "Preparing BrainFlow Synthetic Board...")
        executor.execute {
            try {
                val params = BrainFlowInputParams()
                val shim = BoardShim(boardId, params)
                shim.prepare_session()
                shim.start_stream(450000)

                board = shim
                isRunning = true

                val sr = BoardShim.get_sampling_rate(boardId)
                val eegChannels = BoardShim.get_eeg_channels(boardId)
                val eegNames = BoardShim.get_eeg_names(boardId)
                val tsChannel = BoardShim.get_timestamp_channel(boardId)
                val markerChannel = BoardShim.get_marker_channel(boardId)

                val namesPreview = eegNames.take(8).joinToString(", ")
                postUi {
                    dataText.text = buildString {
                        appendLine("Source: BrainFlow Synthetic Board (synthetic, no hardware)")
                        appendLine("Board ID: $boardId")
                        appendLine("Sampling rate: $sr Hz")
                        appendLine("EEG channels: ${eegChannels.size}")
                        appendLine("EEG names (first 8): $namesPreview")
                        appendLine("Timestamp channel: $tsChannel")
                        appendLine("Marker channel: $markerChannel")
                        appendLine()
                        appendLine("Press 'Refresh snapshot' to pull latest samples.")
                    }
                    renderStatus("running", "Streaming synthetic data.")
                }
            } catch (e: Exception) {
                board = null
                isRunning = false
                postUi {
                    renderStatus("error", "Start failed: ${e.message}")
                    dataText.text = "Error details:\n${e}\n\nNote: ensure brainflow-android.aar is in app/libs/."
                }
            }
        }
    }

    private fun stopSynthetic() {
        executor.execute {
            val shim = board
            try {
                if (shim != null) {
                    try {
                        // Drain remaining data before stop (for a real app, persist this).
                        val data = shim.get_board_data()
                        postUi {
                            appendLineToData("Stopped. Final buffer shape: ${data.size} rows x ${if (data.isNotEmpty()) data[0].size else 0} samples")
                        }
                    } catch (_: Exception) {
                        // ignore drain errors during stop
                    }
                    try { shim.stop_stream() } catch (_: Exception) {}
                    try { shim.release_session() } catch (_: Exception) {}
                }
            } finally {
                board = null
                isRunning = false
                postUi { renderStatus("stopped", "Session released.") }
            }
        }
    }

    private fun refreshSnapshot() {
        val shim = board ?: run {
            renderStatus("idle", "No active session. Start Synthetic first.")
            return
        }
        executor.execute {
            try {
                val data = shim.get_current_board_data(128) // latest 128 samples, does not drain
                val rows = data.size
                val cols = if (rows > 0) data[0].size else 0
                val sr = BoardShim.get_sampling_rate(boardId)
                val eegChannels = BoardShim.get_eeg_channels(boardId)
                val tsChannel = BoardShim.get_timestamp_channel(boardId)

                val sb = StringBuilder()
                sb.appendLine("Snapshot at ${now()}")
                sb.appendLine("Rows: $rows, Samples: $cols, SR: $sr Hz")
                if (cols > 0 && tsChannel >= 0 && tsChannel < rows) {
                    val ts0 = data[tsChannel][0]
                    val ts1 = data[tsChannel][cols - 1]
                    sb.appendLine("Timestamp range: ${"%.6f".format(ts0)} .. ${"%.6f".format(ts1)}")
                }
                sb.appendLine()
                sb.appendLine("First 4 EEG channels (latest 5 values):")
                for (i in 0 until minOf(4, eegChannels.size)) {
                    val ch = eegChannels[i]
                    val start = maxOf(0, cols - 5)
                    val values = (start until cols).joinToString(", ") { idx ->
                        "%.3f".format(data[ch][idx])
                    }
                    sb.appendLine("  ch$rowOrCh($ch): [$values]")
                }
                sb.appendLine()
                sb.appendLine("NOTE: Synthetic data only. Not biological. Not diagnostic.")

                postUi { dataText.text = sb.toString() }
            } catch (e: Exception) {
                postUi { renderStatus("error", "Snapshot failed: ${e.message}") }
            }
        }
    }

    private fun rowOrCh(ch: Int): String = "row"

    private fun appendLineToData(line: String) {
        dataText.text = dataText.text.toString() + "\n" + line
    }

    private fun renderStatus(state: String, detail: String) {
        statusText.text = "Status: $state\n$detail\nTime: ${now()}\nData origin: synthetic (BrainFlow Synthetic Board)"
    }

    private fun postUi(block: () -> Unit) {
        runOnUiThread { block() }
    }

    private fun now(): String {
        return SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(Date())
    }

    override fun onDestroy() {
        super.onDestroy()
        // Best-effort cleanup. Do not block UI thread with board calls.
        val shim = board
        board = null
        isRunning = false
        executor.execute {
            try {
                if (shim != null) {
                    try { shim.stop_stream() } catch (_: Exception) {}
                    try { shim.release_session() } catch (_: Exception) {}
                }
            } catch (_: Exception) {
            }
        }
        executor.shutdown()
    }
}
