import 'dart:async';
import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';

import '../config.dart';
import '../models/recognition_result.dart';
import '../services/api_service.dart';
import '../services/history_service.dart';
import '../services/settings_service.dart';
import '../services/tts_service.dart';
import '../widgets/feedback_sheet.dart';

/// Real-Time Recognition & Conversion module.
///
/// The phone records short clips (kClipDuration) and uploads each one to the
/// Flask server, which runs MediaPipe + the CNN-LSTM. Two modes:
///   * Sign once : tap -> 3-2-1 countdown -> one clip -> result
///   * Live mode : records clip after clip continuously; each result appears
///                 as soon as it arrives (near-real-time, ~1 result / 2-4 s)
class RecognizeScreen extends StatefulWidget {
  const RecognizeScreen({super.key});

  @override
  State<RecognizeScreen> createState() => _RecognizeScreenState();
}

class _RecognizeScreenState extends State<RecognizeScreen> with WidgetsBindingObserver {
  List<CameraDescription> _cameras = [];
  CameraController? _cam;
  int _camIndex = 0;
  String? _camError;

  bool _live = false;
  bool _recording = false;
  int _pending = 0; // uploads in flight
  int? _countdown;
  RecognitionResult? _result;
  String? _message;
  String? _lastSavedLabel;
  DateTime _lastSavedAt = DateTime(2000);

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _initCameras();
  }

  @override
  void dispose() {
    _live = false;
    WidgetsBinding.instance.removeObserver(this);
    _cam?.dispose();
    super.dispose();
  }

  // release the camera when the app goes to background
  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    final c = _cam;
    if (state == AppLifecycleState.inactive || state == AppLifecycleState.paused) {
      if (c == null) return;
      _live = false;
      _cam = null;
      c.dispose();
      if (mounted) setState(() {});
    } else if (state == AppLifecycleState.resumed && c == null) {
      _startCamera();
    }
  }

  Future<void> _initCameras() async {
    try {
      _cameras = await availableCameras();
      // default to the FRONT camera so a deaf user can sign at their own phone
      final front = _cameras.indexWhere((c) => c.lensDirection == CameraLensDirection.front);
      _camIndex = front >= 0 ? front : 0;
      await _startCamera();
    } catch (e) {
      if (mounted) setState(() => _camError = 'Camera error: $e');
    }
  }

  Future<void> _startCamera() async {
    if (_cameras.isEmpty) return;
    final old = _cam;
    _cam = null;
    await old?.dispose();
    final c = CameraController(_cameras[_camIndex], ResolutionPreset.medium, enableAudio: false);
    try {
      await c.initialize();
      if (!mounted) {
        await c.dispose();
        return;
      }
      setState(() => _cam = c);
    } on CameraException catch (e) {
      if (mounted) setState(() => _camError = e.description ?? e.code);
    }
  }

  Future<void> _switchCamera() async {
    if (_cameras.length < 2 || _recording || _live) return;
    _camIndex = (_camIndex + 1) % _cameras.length;
    await _startCamera();
  }

  /// Record exactly one clip and return its file path.
  Future<String?> _recordClip() async {
    final c = _cam;
    if (c == null || !c.value.isInitialized || c.value.isRecordingVideo) return null;
    setState(() => _recording = true);
    try {
      await c.startVideoRecording();
      await Future.delayed(kClipDuration);
      final file = await c.stopVideoRecording();
      return file.path;
    } catch (e) {
      _message = 'Recording failed: $e';
      return null;
    } finally {
      if (mounted) setState(() => _recording = false);
    }
  }

  Future<void> _send(String path) async {
    setState(() => _pending++);
    try {
      final r = await ApiService.instance
          .predict(path, keepClip: SettingsService.instance.settings.value.shareClips);
      if (!mounted) return;
      await _handleResult(r);
    } catch (e) {
      if (mounted) setState(() => _message = 'Cannot reach server: $e');
    } finally {
      try {
        File(path).deleteSync();
      } catch (_) {}
      if (mounted) setState(() => _pending--);
    }
  }

  Future<void> _handleResult(RecognitionResult r) async {
    // In live mode ignore "no hands" clips so the last good result stays visible.
    if (_live && r.status == 'no_hands') return;
    setState(() {
      _result = r;
      _message = switch (r.status) {
        'no_hands' => 'No hands detected – keep both hands and upper body in view.',
        'uncertain' => 'Not sure. Did you mean one of these?',
        _ => null,
      };
    });
    if (!r.isOk) return;

    final s = SettingsService.instance.settings.value;
    final text = r.best!.text(s.language);
    // avoid saving/speaking the same sign repeatedly while holding it in live mode
    final dup = r.best!.label == _lastSavedLabel &&
        DateTime.now().difference(_lastSavedAt) < const Duration(seconds: 4);
    if (dup) return;
    _lastSavedLabel = r.best!.label;
    _lastSavedAt = DateTime.now();
    if (s.autoSpeak) TtsService.instance.speak(text);
    HistoryService.instance.add(r).catchError((_) {});
  }

  Future<void> _single() async {
    if (_recording || _live) return;
    for (var i = 3; i > 0; i--) {
      setState(() => _countdown = i);
      await Future.delayed(const Duration(milliseconds: 700));
      if (!mounted) return;
    }
    setState(() {
      _countdown = null;
      _message = null;
    });
    final path = await _recordClip();
    if (path != null) await _send(path);
  }

  Future<void> _toggleLive() async {
    if (_live) {
      setState(() => _live = false);
      return;
    }
    setState(() {
      _live = true;
      _message = null;
    });
    while (_live && mounted) {
      final path = await _recordClip();
      if (path == null) break;
      unawaited(_send(path)); // upload while the next clip records
      // don't flood a slow server: wait while 2 uploads are already pending
      while (_pending >= 2 && _live && mounted) {
        await Future.delayed(const Duration(milliseconds: 100));
      }
    }
    if (mounted) setState(() => _live = false);
  }

  @override
  Widget build(BuildContext context) {
    final s = SettingsService.instance.settings.value;
    return Scaffold(
      appBar: AppBar(
        title: const Text('Translate BIM'),
        actions: [
          IconButton(
              onPressed: _switchCamera,
              tooltip: 'Switch camera',
              icon: const Icon(Icons.cameraswitch_outlined)),
        ],
      ),
      body: Column(
        children: [
          Expanded(child: _preview()),
          _resultPanel(s),
          _controls(),
        ],
      ),
    );
  }

  Widget _preview() {
    if (_camError != null) return Center(child: Text(_camError!));
    final c = _cam;
    if (c == null || !c.value.isInitialized) {
      return const Center(child: CircularProgressIndicator());
    }
    return Stack(
      fit: StackFit.expand,
      children: [
        ClipRect(
          child: FittedBox(
            fit: BoxFit.cover,
            child: SizedBox(
              width: c.value.previewSize?.height ?? 480,
              height: c.value.previewSize?.width ?? 640,
              child: CameraPreview(c),
            ),
          ),
        ),
        if (_recording)
          Positioned(
            top: 12,
            left: 12,
            child: Chip(
              avatar: const Icon(Icons.fiber_manual_record, color: Colors.red, size: 16),
              label: Text(_live ? 'LIVE' : 'Recording'),
            ),
          ),
        if (_pending > 0)
          const Positioned(
              top: 16,
              right: 16,
              child: SizedBox(
                  width: 24, height: 24, child: CircularProgressIndicator(strokeWidth: 3))),
        if (_countdown != null)
          Center(
            child: Text('$_countdown',
                style: const TextStyle(
                    fontSize: 96,
                    color: Colors.white,
                    fontWeight: FontWeight.bold,
                    shadows: [Shadow(blurRadius: 12)])),
          ),
      ],
    );
  }

  Widget _resultPanel(AppSettings s) {
    final r = _result;
    final theme = Theme.of(context);
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.fromLTRB(16, 12, 16, 4),
      color: theme.colorScheme.surfaceContainerHighest,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          if (r != null && r.isOk) ...[
            Row(children: [
              Expanded(
                child: Text(r.best!.text(s.language),
                    style: theme.textTheme.headlineMedium?.copyWith(fontWeight: FontWeight.bold)),
              ),
              IconButton(
                  icon: const Icon(Icons.volume_up),
                  onPressed: () => TtsService.instance.speak(r.best!.text(s.language))),
              IconButton(
                  icon: const Icon(Icons.flag_outlined),
                  tooltip: 'Wrong translation?',
                  onPressed: () => showFeedbackSheet(context, r)),
            ]),
            if (s.language == 'ms' && r.best!.textEn.isNotEmpty)
              Text(r.best!.textEn, style: theme.textTheme.bodyMedium),
            const SizedBox(height: 6),
            LinearProgressIndicator(value: r.best!.confidence),
            Text(
                'Confidence ${(r.best!.confidence * 100).toStringAsFixed(0)}% · '
                '${(r.totalMs / 1000).toStringAsFixed(1)} s',
                style: theme.textTheme.bodySmall),
          ],
          if (_message != null)
            Padding(
              padding: const EdgeInsets.symmetric(vertical: 6),
              child: Text(_message!, style: TextStyle(color: theme.colorScheme.error)),
            ),
          if (r != null && r.status == 'uncertain')
            Wrap(
              spacing: 8,
              children: r.top3
                  .map((c) => ActionChip(
                        label: Text(
                            '${c.text(s.language)} ${(c.confidence * 100).toStringAsFixed(0)}%'),
                        onPressed: () => TtsService.instance.speak(c.text(s.language)),
                      ))
                  .toList(),
            ),
          if (r == null && _message == null)
            Text('Keep your upper body and both hands in the frame, then tap Sign once or Live mode.',
                style: theme.textTheme.bodyMedium),
        ],
      ),
    );
  }

  Widget _controls() {
    return SafeArea(
      top: false,
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Row(
          children: [
            Expanded(
              child: FilledButton.icon(
                onPressed: (_recording || _live || _countdown != null) ? null : _single,
                icon: const Icon(Icons.pan_tool_alt),
                label: const Padding(padding: EdgeInsets.all(12), child: Text('Sign once')),
              ),
            ),
            const SizedBox(width: 12),
            Expanded(
              child: FilledButton.tonalIcon(
                onPressed: _countdown != null ? null : _toggleLive,
                icon: Icon(_live ? Icons.stop : Icons.play_arrow),
                label: Padding(
                    padding: const EdgeInsets.all(12),
                    child: Text(_live ? 'Stop live' : 'Live mode')),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
