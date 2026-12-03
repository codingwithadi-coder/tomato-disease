import 'dart:io';

import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

import '../config.dart';
import '../models/prediction.dart';
import '../services/api_service.dart';
import '../services/tflite_service.dart';
import 'result_screen.dart';

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  final ImagePicker _picker = ImagePicker();
  final ApiService _api = const ApiService();

  File? _image;
  bool _busy = false;
  bool _onDevice = AppConfig.preferOnDevice;
  bool _modelReady = false;
  String? _modelError;

  @override
  void initState() {
    super.initState();
    _warmUp();
  }

  Future<void> _warmUp() async {
    try {
      await TfliteService.instance.load();
      if (mounted) setState(() => _modelReady = true);
    } catch (e) {
      if (mounted) setState(() => _modelError = '$e');
    }
  }

  Future<void> _pick(ImageSource source) async {
    if (_busy) return;
    try {
      final picked = await _picker.pickImage(
        source: source,
        maxWidth: 1600,
        imageQuality: 92,
      );
      if (picked == null) return;
      final file = File(picked.path);
      setState(() {
        _image = file;
        _busy = true;
      });

      final ScanResult result = (_onDevice && _modelReady)
          ? await TfliteService.instance.predict(file)
          : await _api.predict(file);

      if (!mounted) return;
      await Navigator.of(context).push(
        MaterialPageRoute(
          builder: (_) => ResultScreen(image: file, result: result),
        ),
      );
    } on FormatException catch (e) {
      _showError(e.message.toString());
    } catch (e) {
      _showError(
        _onDevice && !_modelReady
            ? 'On-device model unavailable. Switch to Server mode.'
            : 'Could not analyse the image. $e',
      );
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  void _showError(String message) {
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(content: Text(message), behavior: SnackBarBehavior.floating),
    );
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);

    return Scaffold(
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.fromLTRB(20, 24, 20, 32),
          children: [
            Row(
              children: [
                Container(
                  padding: const EdgeInsets.all(12),
                  decoration: BoxDecoration(
                    color: const Color(0xFF2E7D32),
                    borderRadius: BorderRadius.circular(16),
                  ),
                  child: const Icon(Icons.eco_rounded, color: Colors.white, size: 28),
                ),
                const SizedBox(width: 12),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        'Tomato Doctor',
                        style: theme.textTheme.headlineSmall?.copyWith(fontWeight: FontWeight.w800),
                      ),
                      Text(
                        'MobileNetV2 · 10 leaf conditions',
                        style: theme.textTheme.bodySmall?.copyWith(color: Colors.black54),
                      ),
                    ],
                  ),
                ),
              ],
            ),
            const SizedBox(height: 24),
            _PreviewCard(image: _image, busy: _busy),
            const SizedBox(height: 18),
            SegmentedButton<bool>(
              segments: const [
                ButtonSegment(
                  value: true,
                  icon: Icon(Icons.offline_bolt_outlined),
                  label: Text('On-device'),
                ),
                ButtonSegment(
                  value: false,
                  icon: Icon(Icons.cloud_outlined),
                  label: Text('Server'),
                ),
              ],
              selected: {_onDevice},
              onSelectionChanged: _busy
                  ? null
                  : (value) => setState(() => _onDevice = value.first),
            ),
            const SizedBox(height: 10),
            _EngineStatus(
              onDevice: _onDevice,
              ready: _modelReady,
              error: _modelError,
            ),
            const SizedBox(height: 18),
            FilledButton.icon(
              onPressed: _busy ? null : () => _pick(ImageSource.camera),
              icon: const Icon(Icons.photo_camera_outlined),
              label: const Text('Take a photo'),
            ),
            const SizedBox(height: 10),
            OutlinedButton.icon(
              onPressed: _busy ? null : () => _pick(ImageSource.gallery),
              icon: const Icon(Icons.photo_library_outlined),
              label: const Text('Choose from gallery'),
              style: OutlinedButton.styleFrom(
                minimumSize: const Size.fromHeight(54),
                shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
              ),
            ),
            const SizedBox(height: 24),
            const _TipsCard(),
            const SizedBox(height: 16),
            Text(
              'This app is a decision aid, not a substitute for professional agronomic advice.',
              textAlign: TextAlign.center,
              style: theme.textTheme.bodySmall?.copyWith(color: Colors.black45),
            ),
          ],
        ),
      ),
    );
  }
}

class _PreviewCard extends StatelessWidget {
  const _PreviewCard({required this.image, required this.busy});

  final File? image;
  final bool busy;

  @override
  Widget build(BuildContext context) {
    return Container(
      height: 300,
      decoration: BoxDecoration(
        color: Colors.white,
        borderRadius: BorderRadius.circular(24),
        border: Border.all(color: Colors.black12),
      ),
      clipBehavior: Clip.antiAlias,
      child: Stack(
        fit: StackFit.expand,
        children: [
          if (image != null)
            Image.file(image!, fit: BoxFit.cover)
          else
            Column(
              mainAxisAlignment: MainAxisAlignment.center,
              children: [
                Icon(Icons.local_florist_outlined, size: 64, color: Colors.green.shade300),
                const SizedBox(height: 12),
                const Text(
                  'Point the camera at a single\ninfected leaf',
                  textAlign: TextAlign.center,
                  style: TextStyle(color: Colors.black54, height: 1.4),
                ),
              ],
            ),
          if (busy)
            Container(
              color: Colors.black.withOpacity(0.55),
              child: const Column(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  CircularProgressIndicator(color: Colors.white),
                  SizedBox(height: 14),
                  Text('Analysing leaf…', style: TextStyle(color: Colors.white, fontWeight: FontWeight.w600)),
                ],
              ),
            ),
        ],
      ),
    );
  }
}

class _EngineStatus extends StatelessWidget {
  const _EngineStatus({required this.onDevice, required this.ready, required this.error});

  final bool onDevice;
  final bool ready;
  final String? error;

  @override
  Widget build(BuildContext context) {
    late final Color color;
    late final String text;
    if (!onDevice) {
      color = const Color(0xFF1565C0);
      text = 'Server mode · ${AppConfig.apiBaseUrl}';
    } else if (ready) {
      color = const Color(0xFF2E7D32);
      text = 'Model loaded · works offline';
    } else if (error != null) {
      color = const Color(0xFFC62828);
      text = 'Model missing · add assets/model.tflite';
    } else {
      color = Colors.orange;
      text = 'Loading model…';
    }

    return Row(
      children: [
        Container(
          width: 8,
          height: 8,
          decoration: BoxDecoration(color: color, shape: BoxShape.circle),
        ),
        const SizedBox(width: 8),
        Expanded(
          child: Text(
            text,
            style: Theme.of(context).textTheme.bodySmall?.copyWith(color: Colors.black54),
          ),
        ),
      ],
    );
  }
}

class _TipsCard extends StatelessWidget {
  const _TipsCard();

  @override
  Widget build(BuildContext context) {
    const tips = [
      'Fill the frame with one leaf, top side up',
      'Use daylight and avoid harsh shadows',
      'Keep the background plain (paper or soil)',
      'Retake the photo if confidence is below 45%',
    ];

    return Container(
      padding: const EdgeInsets.all(18),
      decoration: BoxDecoration(
        color: const Color(0xFFEDF7ED),
        borderRadius: BorderRadius.circular(20),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              const Icon(Icons.tips_and_updates_outlined, size: 20, color: Color(0xFF2E7D32)),
              const SizedBox(width: 8),
              Text(
                'For the best accuracy',
                style: Theme.of(context).textTheme.titleSmall?.copyWith(
                      fontWeight: FontWeight.w700,
                      color: const Color(0xFF1B5E20),
                    ),
              ),
            ],
          ),
          const SizedBox(height: 10),
          ...tips.map(
            (tip) => Padding(
              padding: const EdgeInsets.only(bottom: 6),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Text('•  ', style: TextStyle(color: Color(0xFF2E7D32), fontWeight: FontWeight.w800)),
                  Expanded(
                    child: Text(
                      tip,
                      style: Theme.of(context).textTheme.bodySmall?.copyWith(height: 1.4),
                    ),
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}
