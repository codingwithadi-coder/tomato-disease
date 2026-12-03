import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/services.dart' show rootBundle;
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

import '../config.dart';
import '../models/prediction.dart';

/// Runs the exported MobileNetV2 model fully offline.
class TfliteService {
  TfliteService._();
  static final TfliteService instance = TfliteService._();

  Interpreter? _interpreter;
  List<String> _labels = const [];
  Map<String, dynamic> _classInfo = const {};
  int _inputSize = 224;
  bool _ready = false;

  bool get isReady => _ready;
  int get inputSize => _inputSize;

  Future<void> load() async {
    if (_ready) return;

    final metaRaw = await rootBundle.loadString('assets/metadata.json');
    final meta = jsonDecode(metaRaw) as Map<String, dynamic>;
    _labels = (meta['labels'] as List<dynamic>).cast<String>();
    _classInfo = (meta['class_info'] as Map<String, dynamic>?) ?? const {};
    _inputSize = (meta['input_size'] as num?)?.toInt() ?? 224;

    final options = InterpreterOptions()..threads = 2;
    _interpreter = await Interpreter.fromAsset('assets/model.tflite', options: options);
    _ready = true;
  }

  Future<ScanResult> predict(File file) async {
    await load();
    final interpreter = _interpreter!;

    final decoded = img.decodeImage(await file.readAsBytes());
    if (decoded == null) {
      throw const FormatException('Could not decode the selected image');
    }
    final resized = img.copyResize(
      decoded,
      width: _inputSize,
      height: _inputSize,
      interpolation: img.Interpolation.linear,
    );

    final input = Float32List(_inputSize * _inputSize * 3);
    var i = 0;
    for (var y = 0; y < _inputSize; y++) {
      for (var x = 0; x < _inputSize; x++) {
        final p = resized.getPixel(x, y);
        input[i++] = p.r.toDouble();
        input[i++] = p.g.toDouble();
        input[i++] = p.b.toDouble();
      }
    }

    final output = Float32List(_labels.length);
    final stopwatch = Stopwatch()..start();
    // Pass raw byte buffers: tflite_flutter would otherwise try to reshape a
    // flat Float32List into [1, n] and reject the [10] output list.
    interpreter.run(input.buffer.asUint8List(), output.buffer);
    stopwatch.stop();

    final predictions = _topK(output);
    return ScanResult(
      predictions: predictions,
      source: 'on-device',
      latencyMs: stopwatch.elapsedMilliseconds,
    );
  }

  List<Prediction> _topK(Float32List probs) {
    final indices = List<int>.generate(probs.length, (i) => i)
      ..sort((a, b) => probs[b].compareTo(probs[a]));

    return indices.take(AppConfig.topK).map((idx) {
      final label = _labels[idx];
      final info = (_classInfo[label] as Map<String, dynamic>?) ?? const {};
      return Prediction(
        className: label,
        label: (info['display'] as String?) ?? _pretty(label),
        confidence: probs[idx].toDouble(),
        severity: (info['severity'] as String?) ?? 'unknown',
        advice: (info['advice'] as String?) ?? '',
      );
    }).toList();
  }

  String _pretty(String raw) {
    final name = raw.split('___').last.replaceAll('_', ' ');
    if (name.isEmpty) return raw;
    return name[0].toUpperCase() + name.substring(1).toLowerCase();
  }

  void dispose() {
    _interpreter?.close();
    _interpreter = null;
    _ready = false;
  }
}
