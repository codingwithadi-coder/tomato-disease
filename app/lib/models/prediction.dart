/// A single class prediction returned by the on-device model or the API.
class Prediction {
  final String className;
  final String label;
  final double confidence;
  final String severity;
  final String advice;

  const Prediction({
    required this.className,
    required this.label,
    required this.confidence,
    required this.severity,
    required this.advice,
  });

  factory Prediction.fromJson(Map<String, dynamic> json) => Prediction(
        className: json['class'] as String? ?? '',
        label: json['label'] as String? ?? 'Unknown',
        confidence: (json['confidence'] as num?)?.toDouble() ?? 0.0,
        severity: json['severity'] as String? ?? 'unknown',
        advice: json['advice'] as String? ?? '',
      );

  bool get isHealthy => className.endsWith('healthy');

  bool get isConfident => confidence >= 0.45;

  String get confidencePct => '${(confidence * 100).toStringAsFixed(1)}%';
}

/// Full result bundle shown on the result screen.
class ScanResult {
  final List<Prediction> predictions;
  final String source; // "on-device" | "server"
  final int latencyMs;

  const ScanResult({
    required this.predictions,
    required this.source,
    this.latencyMs = 0,
  });

  Prediction get top => predictions.first;

  factory ScanResult.fromJson(Map<String, dynamic> json, {String source = 'server'}) {
    final list = (json['predictions'] as List<dynamic>? ?? [])
        .map((e) => Prediction.fromJson(e as Map<String, dynamic>))
        .toList();
    return ScanResult(
      predictions: list,
      source: source,
      latencyMs: (json['latency_ms'] as num?)?.toInt() ?? 0,
    );
  }
}
