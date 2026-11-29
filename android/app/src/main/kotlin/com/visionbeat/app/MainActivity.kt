package com.visionbeat.app

import android.Manifest
import android.os.Build
import android.os.Bundle
import android.view.KeyEvent
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels

class MainActivity : ComponentActivity() {
    private val vm: MainViewModel by viewModels()

    private val permissions = registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { result ->
        vm.onPermissions(
            camera = result[Manifest.permission.CAMERA] == true,
            microphone = result[Manifest.permission.RECORD_AUDIO] == true,
        )
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val wanted = buildList {
            add(Manifest.permission.CAMERA)
            add(Manifest.permission.RECORD_AUDIO)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) add(Manifest.permission.BLUETOOTH_CONNECT)
        }
        permissions.launch(wanted.toTypedArray())
        vm.attach(this)
        setContent { VisionBeatScreen(vm) }
    }

    override fun onDestroy() {
        vm.detach(this)
        super.onDestroy()
    }

    /** Volume-up stands in for the glasses' wake button while testing on a phone. */
    override fun onKeyDown(keyCode: Int, event: KeyEvent?): Boolean {
        if (keyCode == KeyEvent.KEYCODE_VOLUME_UP) {
            vm.toggleWake()
            return true
        }
        return super.onKeyDown(keyCode, event)
    }
}
