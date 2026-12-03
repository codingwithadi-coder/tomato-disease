/// App-wide configuration.
class AppConfig {
  /// Base URL of the FastAPI service.
  ///
  /// - Android emulator: 10.0.2.2 reaches the host machine.
  /// - Physical phone: use your computer's LAN IP, e.g. http://192.168.1.20:8000
  /// - Deployed: https://your-service.example.com
  static const String apiBaseUrl = String.fromEnvironment(
    'API_BASE_URL',
    defaultValue: 'http://10.0.2.2:8000',
  );

  static const bool preferOnDevice = true;
  static const int topK = 3;
  static const double confidentThreshold = 0.45;
}
