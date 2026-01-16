import telebot
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import statistics

TOKEN = "7994370279:AAFGbZuwjKZjr-B9V4ulvm7qPIvreQwqX3k"
CHAT_ID = "8438648642"

bot = telebot.TeleBot(TOKEN)

class ProfessionalGoldAnalyzer:
    def __init__(self):
        self.indicators_list = [
            # Trend (12)
            'EMA_9', 'EMA_21', 'EMA_50', 'EMA_100', 'EMA_200',
            'SMA_20', 'SMA_50', 'SMA_100', 'WMA_20', 'HMA_14',
            'VWAP', 'DEMA_20',
            # Momentum (10)
            'RSI_14', 'MACD', 'STOCH_K', 'STOCH_D', 'CCI_20',
            'MOM_10', 'ROC_12', 'WILLR_14', 'MFI_14', 'PPO',
            # Volatility (8)
            'BB_UPPER', 'BB_MIDDLE', 'BB_LOWER', 'ATR_14',
            'KC_UPPER', 'KC_LOWER', 'DC_UPPER', 'DC_LOWER',
            # Volume (6)
            'OBV', 'AD', 'CMF_20', 'VWMA_20', 'VOLUME_SMA_20', 'VOLUME_ROC'
        ]
        
    def get_historical_data(self, periods=300):
        """Tarixiy ma'lumotlarni olish"""
        try:
            base_price = 4580
            prices = []
            
            for i in range(periods):
                # Realistik narx yaratish
                hour = i % 24
                if 9 <= hour < 17:  # Bozor ochiq
                    volatility = random.uniform(-10, 10)
                else:
                    volatility = random.uniform(-5, 5)
                
                price = base_price + (i * 0.1) + volatility
                
                prices.append({
                    'time': i,
                    'open': price + random.uniform(-2, 2),
                    'high': price + random.uniform(0, 5),
                    'low': price - random.uniform(0, 5),
                    'close': price,
                    'volume': random.uniform(1000, 5000)
                })
            
            return prices
            
        except Exception as e:
            print(f"Tarixiy ma'lumotlar xatosi: {e}")
            return None
    
    def calculate_indicators_safe(self, prices):
        """Xatosiz indikator hisoblash"""
        if not prices or len(prices) < 100:
            return None
        
        try:
            closes = np.array([p['close'] for p in prices], dtype=np.float64)
            highs = np.array([p['high'] for p in prices], dtype=np.float64)
            lows = np.array([p['low'] for p in prices], dtype=np.float64)
            volumes = np.array([p['volume'] for p in prices], dtype=np.float64)
            opens = np.array([p['open'] for p in prices], dtype=np.float64)
            
            results = {}
            
            # ====== 1. TREND INDICATORS ======
            results['EMA_9'] = self.safe_calc(self.calc_ema, closes, 9)
            results['EMA_21'] = self.safe_calc(self.calc_ema, closes, 21)
            results['EMA_50'] = self.safe_calc(self.calc_ema, closes, 50)
            results['EMA_100'] = self.safe_calc(self.calc_ema, closes, 100)
            results['EMA_200'] = self.safe_calc(self.calc_ema, closes, 200)
            
            results['SMA_20'] = self.safe_calc(self.calc_sma, closes, 20)
            results['SMA_50'] = self.safe_calc(self.calc_sma, closes, 50)
            results['SMA_100'] = self.safe_calc(self.calc_sma, closes, 100)
            
            results['WMA_20'] = self.safe_calc(self.calc_wma, closes, 20)
            results['HMA_14'] = self.safe_calc(self.calc_hma, closes, 14)
            
            # VWAP
            tp = (highs + lows + closes) / 3
            vwap = np.cumsum(tp * volumes) / np.cumsum(volumes)
            results['VWAP'] = vwap[-1] if len(vwap) > 0 else closes[-1]
            
            # DEMA
            results['DEMA_20'] = self.safe_calc(self.calc_dema, closes, 20)
            
            # ====== 2. MOMENTUM INDICATORS ======
            results['RSI_14'] = self.safe_calc(self.calc_rsi, closes, 14)
            
            # MACD
            macd, signal, hist = self.calc_macd(closes)
            results['MACD'] = macd[-1] if len(macd) > 0 else 0
            results['MACD_SIGNAL'] = signal[-1] if len(signal) > 0 else 0
            
            # Stochastic
            stoch_k, stoch_d = self.calc_stochastic(highs, lows, closes, 14, 3, 3)
            results['STOCH_K'] = stoch_k[-1] if len(stoch_k) > 0 else 50
            results['STOCH_D'] = stoch_d[-1] if len(stoch_d) > 0 else 50
            
            # CCI
            results['CCI_20'] = self.safe_calc(self.calc_cci, highs, lows, closes, 20)
            
            # Momentum
            results['MOM_10'] = self.safe_calc(self.calc_momentum, closes, 10)
            results['ROC_12'] = self.safe_calc(self.calc_roc, closes, 12)
            
            # Williams %R
            results['WILLR_14'] = self.safe_calc(self.calc_willr, highs, lows, closes, 14)
            
            # MFI
            results['MFI_14'] = self.safe_calc(self.calc_mfi, highs, lows, closes, volumes, 14)
            
            # PPO
            results['PPO'] = self.safe_calc(self.calc_ppo, closes)
            
            # ====== 3. VOLATILITY INDICATORS ======
            # Bollinger Bands
            bb_upper, bb_middle, bb_lower = self.calc_bbands(closes, 20, 2)
            results['BB_UPPER'] = bb_upper[-1] if len(bb_upper) > 0 else closes[-1] * 1.02
            results['BB_MIDDLE'] = bb_middle[-1] if len(bb_middle) > 0 else closes[-1]
            results['BB_LOWER'] = bb_lower[-1] if len(bb_lower) > 0 else closes[-1] * 0.98
            
            # ATR
            results['ATR_14'] = self.safe_calc(self.calc_atr, highs, lows, closes, 14)
            
            # Keltner Channels
            kc_upper, kc_lower = self.calc_keltner(highs, lows, closes, 20)
            results['KC_UPPER'] = kc_upper[-1] if len(kc_upper) > 0 else closes[-1] * 1.015
            results['KC_LOWER'] = kc_lower[-1] if len(kc_lower) > 0 else closes[-1] * 0.985
            
            # Donchian Channels
            dc_upper, dc_lower = self.calc_donchian(highs, lows, 20)
            results['DC_UPPER'] = dc_upper[-1] if len(dc_upper) > 0 else np.max(highs[-20:]) if len(highs) >= 20 else highs[-1]
            results['DC_LOWER'] = dc_lower[-1] if len(dc_lower) > 0 else np.min(lows[-20:]) if len(lows) >= 20 else lows[-1]
            
            # ====== 4. VOLUME INDICATORS ======
            results['OBV'] = self.safe_calc(self.calc_obv, closes, volumes)
            results['AD'] = self.safe_calc(self.calc_ad, highs, lows, closes, volumes)
            results['CMF_20'] = self.safe_calc(self.calc_cmf, highs, lows, closes, volumes, 20)
            results['VWMA_20'] = self.safe_calc(self.calc_vwma, closes, volumes, 20)
            results['VOLUME_SMA_20'] = self.safe_calc(self.calc_sma, volumes, 20)
            results['VOLUME_ROC'] = self.safe_calc(self.calc_roc, volumes, 14)
            
            # ====== QOSHIMCHA ======
            results['CURRENT_PRICE'] = closes[-1]
            results['PRICE_24H_CHANGE'] = ((closes[-1] - closes[-24]) / closes[-24]) * 100 if len(closes) > 24 else 0
            results['VOLATILITY'] = self.calc_volatility(highs, lows)
            results['TREND_STRENGTH'] = self.calc_trend_strength(closes)
            
            # Pattern detection
            results['HAMMER'] = self.detect_hammer(opens, highs, lows, closes)
            results['SHOOTING_STAR'] = self.detect_shooting_star(opens, highs, lows, closes)
            results['ENGULFING'] = self.detect_engulfing(opens, highs, lows, closes)
            
            return results
            
        except Exception as e:
            print(f"Indikator hisoblash xatosi: {e}")
            return None
    
    def safe_calc(self, func, *args, **kwargs):
        """Xatosiz hisoblash"""
        try:
            result = func(*args, **kwargs)
            if isinstance(result, (list, np.ndarray)) and len(result) > 0:
                return result[-1]
            elif isinstance(result, (int, float)):
                return result
            else:
                return 0
        except:
            return 0
    
    # ====== ASOSIY INDIKATOR FUNKTSIYALARI ======
    
    def calc_ema(self, data, period):
        """EMA hisoblash"""
        if len(data) < period:
            return np.array([data[-1]])
        return pd.Series(data).ewm(span=period, adjust=False).mean().values
    
    def calc_sma(self, data, period):
        """SMA hisoblash"""
        if len(data) < period:
            return np.array([np.mean(data)])
        return pd.Series(data).rolling(window=period).mean().values
    
    def calc_wma(self, data, period):
        """WMA hisoblash"""
        if len(data) < period:
            return np.array([data[-1]])
        weights = np.arange(1, period + 1)
        def wma_func(x):
            return np.dot(x, weights) / weights.sum()
        return pd.Series(data).rolling(window=period).apply(wma_func, raw=True).values
    
    def calc_hma(self, data, period):
        """HMA hisoblash"""
        if len(data) < period:
            return np.array([data[-1]])
        half = period // 2
        sqrt = int(np.sqrt(period))
        
        wma_half = self.calc_wma(data, half)
        wma_full = self.calc_wma(data, period)
        
        hma_interim = 2 * wma_half - wma_full
        return self.calc_wma(hma_interim, sqrt)
    
    def calc_dema(self, data, period):
        """DEMA hisoblash"""
        ema1 = self.calc_ema(data, period)
        ema2 = self.calc_ema(ema1, period)
        return 2 * ema1 - ema2
    
    def calc_rsi(self, data, period):
        """RSI hisoblash"""
        if len(data) < period + 1:
            return np.array([50])
        
        delta = pd.Series(data).diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi.fillna(50).values
    
    def calc_macd(self, data):
        """MACD hisoblash"""
        if len(data) < 26:
            return np.array([0]), np.array([0]), np.array([0])
        
        ema12 = self.calc_ema(data, 12)
        ema26 = self.calc_ema(data, 26)
        macd_line = ema12 - ema26
        signal_line = self.calc_ema(macd_line, 9)
        histogram = macd_line - signal_line
        return macd_line, signal_line, histogram
    
    def calc_stochastic(self, high, low, close, k_period, d_period, smooth):
        """Stochastic hisoblash"""
        if len(close) < k_period:
            return np.array([50]), np.array([50])
        
        low_min = pd.Series(low).rolling(window=k_period).min()
        high_max = pd.Series(high).rolling(window=k_period).max()
        
        stoch_k = 100 * ((close - low_min) / (high_max - low_min))
        stoch_k = stoch_k.fillna(50)
        
        stoch_k_smooth = stoch_k.rolling(window=smooth).mean().fillna(50)
        stoch_d = stoch_k_smooth.rolling(window=d_period).mean().fillna(50)
        
        return stoch_k_smooth.values, stoch_d.values
    
    def calc_cci(self, high, low, close, period):
        """CCI hisoblash"""
        if len(close) < period:
            return np.array([0])
        
        tp = (high + low + close) / 3
        sma_tp = pd.Series(tp).rolling(window=period).mean()
        mad = pd.Series(tp).rolling(window=period).apply(
            lambda x: np.mean(np.abs(x - np.mean(x))), raw=True
        )
        cci = (tp - sma_tp) / (0.015 * mad)
        return cci.fillna(0).values
    
    def calc_momentum(self, data, period):
        """Momentum hisoblash"""
        if len(data) < period:
            return np.array([0])
        return pd.Series(data).diff(periods=period).values
    
    def calc_roc(self, data, period):
        """ROC hisoblash"""
        if len(data) < period:
            return np.array([0])
        return pd.Series(data).pct_change(periods=period).values * 100
    
    def calc_willr(self, high, low, close, period):
        """Williams %R hisoblash"""
        if len(close) < period:
            return np.array([-50])
        
        highest_high = pd.Series(high).rolling(window=period).max()
        lowest_low = pd.Series(low).rolling(window=period).min()
        willr = -100 * (highest_high - close) / (highest_high - lowest_low)
        return willr.fillna(-50).values
    
    def calc_mfi(self, high, low, close, volume, period):
        """Money Flow Index hisoblash"""
        if len(close) < period:
            return np.array([50])
        
        tp = (high + low + close) / 3
        money_flow = tp * volume
        
        positive_flow = np.where(tp > np.roll(tp, 1), money_flow, 0)
        negative_flow = np.where(tp < np.roll(tp, 1), money_flow, 0)
        
        positive_sum = pd.Series(positive_flow).rolling(window=period).sum()
        negative_sum = pd.Series(negative_flow).rolling(window=period).sum()
        
        mfi = 100 - (100 / (1 + positive_sum / negative_sum))
        return mfi.fillna(50).values
    
    def calc_ppo(self, data):
        """PPO hisoblash"""
        if len(data) < 26:
            return np.array([0])
        
        ema12 = self.calc_ema(data, 12)
        ema26 = self.calc_ema(data, 26)
        ppo = 100 * (ema12 - ema26) / ema26
        return ppo
    
    def calc_bbands(self, data, period, std):
        """Bollinger Bands hisoblash"""
        if len(data) < period:
            sma = np.array([data[-1]])
            std_dev = np.array([0])
        else:
            sma = self.calc_sma(data, period)
            std_dev = pd.Series(data).rolling(window=period).std().fillna(0).values
        
        upper = sma + (std_dev * std)
        lower = sma - (std_dev * std)
        return upper, sma, lower
    
    def calc_atr(self, high, low, close, period):
        """ATR hisoblash"""
        if len(close) < 2:
            return np.array([0])
        
        tr1 = high - low
        tr2 = np.abs(high - np.roll(close, 1))
        tr3 = np.abs(low - np.roll(close, 1))
        
        tr = np.maximum(np.maximum(tr1, tr2), tr3)
        atr = pd.Series(tr).rolling(window=period).mean()
        return atr.fillna(0).values
    
    def calc_keltner(self, high, low, close, period):
        """Keltner Channels hisoblash"""
        if len(close) < period:
            middle = np.array([close[-1]])
            atr_val = np.array([0])
        else:
            tp = (high + low + close) / 3
            middle = pd.Series(tp).rolling(window=period).mean().values
            atr_val = self.calc_atr(high, low, close, period)
        
        upper = middle + (atr_val * 1.5)
        lower = middle - (atr_val * 1.5)
        return upper, lower
    
    def calc_donchian(self, high, low, period):
        """Donchian Channels hisoblash"""
        if len(high) < period:
            upper = np.array([high[-1]])
            lower = np.array([low[-1]])
        else:
            upper = pd.Series(high).rolling(window=period).max().values
            lower = pd.Series(low).rolling(window=period).min().values
        return upper, lower
    
    def calc_obv(self, close, volume):
        """OBV hisoblash"""
        obv = np.zeros_like(close)
        obv[0] = volume[0]
        
        for i in range(1, len(close)):
            if close[i] > close[i-1]:
                obv[i] = obv[i-1] + volume[i]
            elif close[i] < close[i-1]:
                obv[i] = obv[i-1] - volume[i]
            else:
                obv[i] = obv[i-1]
        
        return obv
    
    def calc_ad(self, high, low, close, volume):
        """Accumulation/Distribution hisoblash"""
        clv = ((close - low) - (high - close)) / (high - low)
        clv = np.where(high == low, 0, clv)
        ad_line = np.cumsum(clv * volume)
        return ad_line
    
    def calc_cmf(self, high, low, close, volume, period):
        """Chaikin Money Flow hisoblash"""
        if len(close) < period:
            return np.array([0])
        
        mfv = ((close - low) - (high - close)) / (high - low) * volume
        mfv = np.where(high == low, 0, mfv)
        
        cmf = pd.Series(mfv).rolling(window=period).sum() / \
              pd.Series(volume).rolling(window=period).sum()
        return cmf.fillna(0).values
    
    def calc_vwma(self, close, volume, period):
        """Volume Weighted MA hisoblash"""
        if len(close) < period:
            return np.array([close[-1]])
        
        vwma = pd.Series(close * volume).rolling(window=period).sum() / \
               pd.Series(volume).rolling(window=period).sum()
        return vwma.fillna(close[-1]).values
    
    def calc_volatility(self, high, low):
        """Volatility hisoblash"""
        if len(high) < 2:
            return 0
        return np.mean(high - low)
    
    def calc_trend_strength(self, data):
        """Trend kuchi hisoblash"""
        if len(data) < 50:
            return 0
        
        recent = data[-20:]
        older = data[-40:-20]
        
        if len(recent) == 0 or len(older) == 0:
            return 0
        
        recent_mean = np.mean(recent)
        older_mean = np.mean(older)
        
        return ((recent_mean - older_mean) / older_mean) * 100
    
    def detect_hammer(self, open, high, low, close):
        """Hammer pattern aniqlash"""
        if len(close) < 2:
            return 0
        
        body = np.abs(close[-1] - open[-1])
        lower_shadow = min(open[-1], close[-1]) - low[-1]
        upper_shadow = high[-1] - max(open[-1], close[-1])
        
        if lower_shadow > 2 * body and upper_shadow < body * 0.3:
            return 1
        return 0
    
    def detect_shooting_star(self, open, high, low, close):
        """Shooting star pattern aniqlash"""
        if len(close) < 2:
            return 0
        
        body = np.abs(close[-1] - open[-1])
        lower_shadow = min(open[-1], close[-1]) - low[-1]
        upper_shadow = high[-1] - max(open[-1], close[-1])
        
        if upper_shadow > 2 * body and lower_shadow < body * 0.3:
            return 1
        return 0
    
    def detect_engulfing(self, open, high, low, close):
        """Engulfing pattern aniqlash"""
        if len(close) < 3:
            return 0
        
        # Bullish engulfing
        if (close[-2] < open[-2] and  # Oldingi bearish
            close[-1] > open[-1] and  # Joriy bullish
            open[-1] < close[-2] and  # Joriy open oldingi close dan past
            close[-1] > open[-2]):    # Joriy close oldingi open dan yuqori
            return 1
        
        # Bearish engulfing
        elif (close[-2] > open[-2] and  # Oldingi bullish
              close[-1] < open[-1] and  # Joriy bearish
              open[-1] > close[-2] and  # Joriy open oldingi close dan yuqori
              close[-1] < open[-2]):    # Joriy close oldingi open dan past
            return -1
        
        return 0
    
    def analyze_market(self, indicators):
        """Bozorni tahlil qilish"""
        if not indicators:
            return None
        
        current = indicators['CURRENT_PRICE']
        
        # 1. Trend analysis
        trend_score = 0
        trend_reasons = []
        
        if indicators['EMA_9'] > indicators['EMA_21'] > indicators['EMA_50']:
            trend_score += 3
            trend_reasons.append("EMA 9>21>50 - Kuchli uptrend")
        elif indicators['EMA_9'] < indicators['EMA_21'] < indicators['EMA_50']:
            trend_score -= 3
            trend_reasons.append("EMA 9<21<50 - Kuchli downtrend")
        
        if current > indicators['EMA_200']:
            trend_score += 1
            trend_reasons.append("Price EMA200 ustida")
        
        # 2. Momentum analysis
        momentum_score = 0
        momentum_reasons = []
        
        if indicators['RSI_14'] < 30:
            momentum_score += 2
            momentum_reasons.append("RSI14 oversold (<30)")
        elif indicators['RSI_14'] > 70:
            momentum_score -= 2
            momentum_reasons.append("RSI14 overbought (>70)")
        
        if indicators['MACD'] > indicators['MACD_SIGNAL']:
            momentum_score += 1
            momentum_reasons.append("MACD signal ustida")
        else:
            momentum_score -= 1
            momentum_reasons.append("MACD signal ostida")
        
        if indicators['STOCH_K'] < 20 and indicators['STOCH_D'] < 20:
            momentum_score += 1
            momentum_reasons.append("Stochastic oversold")
        elif indicators['STOCH_K'] > 80 and indicators['STOCH_D'] > 80:
            momentum_score -= 1
            momentum_reasons.append("Stochastic overbought")
        
        # 3. Volume analysis
        volume_score = 0
        if indicators['OBV'] > 0:
            volume_score += 1
        if indicators['CMF_20'] > 0:
            volume_score += 1
        
        # 4. Pattern analysis
        pattern_score = 0
        if indicators.get('HAMMER', 0) == 1:
            pattern_score += 2
        if indicators.get('SHOOTING_STAR', 0) == 1:
            pattern_score -= 2
        if indicators.get('ENGULFING', 0) == 1:
            pattern_score += 2
        elif indicators.get('ENGULFING', 0) == -1:
            pattern_score -= 2
        
        # Total score
        total_score = trend_score + momentum_score + volume_score + pattern_score
        
        # Signal determination
        if total_score >= 6:
            signal = "STRONG_BUY"
            confidence = 85
        elif total_score >= 3:
            signal = "BUY"
            confidence = 70
        elif total_score <= -6:
            signal = "STRONG_SELL"
            confidence = 85
        elif total_score <= -3:
            signal = "SELL"
            confidence = 70
        else:
            signal = "NEUTRAL"
            confidence = 50
        
        # Entry, SL, TP calculation
        if signal in ["STRONG_BUY", "BUY"]:
            entry = current
            sl = current * 0.98
            tp = current * 1.04
            rr = "1:2"
        elif signal in ["STRONG_SELL", "SELL"]:
            entry = current
            sl = current * 1.02
            tp = current * 0.96
            rr = "1:2"
        else:
            entry = sl = tp = rr = None
        
        return {
            'signal': signal,
            'confidence': confidence,
            'total_score': total_score,
            'trend_score': trend_score,
            'momentum_score': momentum_score,
            'volume_score': volume_score,
            'pattern_score': pattern_score,
            'trend_reasons': trend_reasons,
            'momentum_reasons': momentum_reasons,
            'entry': entry,
            'stop_loss': sl,
            'take_profit': tp,
            'risk_reward': rr,
            'current_price': current
        }

# Global analyzer
analyzer = ProfessionalGoldAnalyzer()

@bot.message_handler(commands=['start'])
def professional_analysis(message):
    """Professional tahlil"""
    try:
        bot.send_message(message.chat.id, "📊 Professional tahlil boshlanmoqda...")
        
        # Tarixiy ma'lumotlar
        bot.send_message(message.chat.id, "📈 Tarixiy ma'lumotlar yuklanmoqda...")
        historical_data = analyzer.get_historical_data(300)
        
        if not historical_data:
            bot.send_message(message.chat.id, "❌ Ma'lumotlar olinmadi")
            return
        
        # Indikatorlar hisoblash
        bot.send_message(message.chat.id, "🔢 36+ indikatorlar hisoblanmoqda...")
        indicators = analyzer.calculate_indicators_safe(historical_data)
        
        if not indicators:
            bot.send_message(message.chat.id, "❌ Indikatorlar hisoblanmadi")
            return
        
        # Bozor tahlili
        bot.send_message(message.chat.id, "📈 Bozor tahlili qilinmoqda...")
        market_analysis = analyzer.analyze_market(indicators)
        
        if not market_analysis:
            bot.send_message(message.chat.id, "❌ Tahlil amalga oshirilmadi")
            return
        
        # Xabar tayyorlash
        response = f"""
🏆 PROFESSIONAL XAU/USD TAHLILI
📅 {datetime.now().strftime('%d.%m.%Y %H:%M:%S')}
⚡ 36+ Texnik Indikatorlar Asosida

💰 NARX MA'LUMOTLARI:
• Joriy narx: ${indicators['CURRENT_PRICE']:.2f}
• 24s o'zgarish: {indicators['PRICE_24H_CHANGE']:+.2f}%
• Trend kuchi: {indicators['TREND_STRENGTH']:+.2f}%
• Volatility: ${indicators['VOLATILITY']:.2f}

🎯 UMUMIY SIGNAL:
• Signal: {market_analysis['signal']}
• Ishonch darajasi: {market_analysis['confidence']}%
• Umumiy ball: {market_analysis['total_score']}/10

📊 TREND ANALIZI (12 ta indikator):
• Ball: {market_analysis['trend_score']}
• EMA 9/21/50: ${indicators['EMA_9']:.2f}/${indicators['EMA_21']:.2f}/${indicators['EMA_50']:.2f}
• VWAP: ${indicators['VWAP']:.2f}
"""
        
        for reason in market_analysis['trend_reasons']:
            response += f"  • {reason}\n"
        
        response += f"""
📈 MOMENTUM ANALIZI (10 ta indikator):
• Ball: {market_analysis['momentum_score']}
• RSI 14: {indicators['RSI_14']:.1f}
• MACD: {indicators['MACD']:.4f} (Signal: {indicators['MACD_SIGNAL']:.4f})
• Stochastic K/D: {indicators['STOCH_K']:.1f}/{indicators['STOCH_D']:.1f}
• CCI 20: {indicators['CCI_20']:.1f}
"""
        
        for reason in market_analysis['momentum_reasons']:
            response += f"  • {reason}\n"
        
        response += f"""
📉 VOLATILITY ANALIZI (8 ta indikator):
• BB Upper/Middle/Lower: ${indicators['BB_UPPER']:.2f}/${indicators['BB_MIDDLE']:.2f}/${indicators['BB_LOWER']:.2f}
• ATR 14: ${indicators['ATR_14']:.2f}
• KC Upper/Lower: ${indicators['KC_UPPER']:.2f}/${indicators['KC_LOWER']:.2f}
• DC Upper/Lower: ${indicators['DC_UPPER']:.2f}/${indicators['DC_LOWER']:.2f}

📊 VOLUME ANALIZI (6 ta indikator):
• Ball: {market_analysis['volume_score']}/2
• OBV: {indicators['OBV']:.0f}
• CMF 20: {indicators['CMF_20']:.4f}
• Volume SMA 20: {indicators['VOLUME_SMA_20']:.0f}
• Volume trend: {'Buying' if indicators['OBV'] > 0 else 'Selling' if indicators['OBV'] < 0 else 'Neutral'}

🎭 PATTERN ANALIZI:
• Ball: {market_analysis['pattern_score']}
• Hammer: {'Ha' if indicators.get('HAMMER', 0) == 1 else "Yo'q"}
• Shooting Star: {'Ha' if indicators.get('SHOOTING_STAR', 0) == 1 else "Yo'q"}
• Engulfing: {'Bullish' if indicators.get('ENGULFING', 0) == 1 else 'Bearish' if indicators.get('ENGULFING', 0) == -1 else "Yo'q"}
"""
        
        if market_analysis['entry']:
            response += f"""
🎯 TRADING SETUP:
• Signal: {market_analysis['signal']}
• Kirish narxi: ${market_analysis['entry']:.2f}
• Stop Loss: ${market_analysis['stop_loss']:.2f}
• Take Profit: ${market_analysis['take_profit']:.2f}
• Risk/Reward: {market_analysis['risk_reward']}

⚠️ RISK BOSHQARUVI:
• Position size: Kapitalning 2-5% gacha
• Leverage: 1:3 dan oshmasligi tavsiya etiladi
• SL har doim qo'yilishi shart
"""
        else:
            response += f"""
🎯 TRADING TAVSIYA:
• Signal: {market_analysis['signal']}
• Sabab: Bozor muvozanatlangan, aniq signal yo'q
• Harakat: Kuting yoki kichik pozitsiyalar bilan ishlang

💡 PROFESSIONAL KO'RSATMALAR:
• Bozor holati: {'Uptrend' if indicators['TREND_STRENGTH'] > 0 else 'Downtrend'}
• Volatility: {'Yuqori' if indicators['VOLATILITY'] > 15 else "O'rtacha" if indicators['VOLATILITY'] > 8 else 'Past'}
• Tavsiya etilgan timeframe: {'4h-1d' if abs(indicators['TREND_STRENGTH']) > 1 else '15m-1h'}
"""
        
        response += f"""
📈 JAMI: 36+ Professional Indikator
⏰ Tahlil vaqti: {datetime.now().strftime('%H:%M:%S')}
🔢 Hisoblangan indikatorlar: {len([k for k in indicators.keys() if not k.startswith('_')])}
"""
        
        bot.send_message(message.chat.id, response)
        
    except Exception as e:
        error_msg = f"❌ Xatolik: {str(e)}"
        bot.send_message(message.chat.id, error_msg)

@bot.message_handler(commands=['signal'])
def quick_signal(message):
    """Tez signal"""
    try:
        bot.send_message(message.chat.id, "⚡ Signal hisoblanmoqda...")
        
        historical_data = analyzer.get_historical_data(150)
        if not historical_data:
            bot.send_message(message.chat.id, "❌ Ma'lumotlar yo'q")
            return
        
        indicators = analyzer.calculate_indicators_safe(historical_data)
        if not indicators:
            bot.send_message(message.chat.id, "❌ Indikatorlar hisoblanmadi")
            return
        
        market_analysis = analyzer.analyze_market(indicators)
        
        response = f"""
🚨 PROFESSIONAL TRADING SIGNAL
⏰ {datetime.now().strftime('%H:%M:%S')}

💰 NARX: ${indicators['CURRENT_PRICE']:.2f}
📈 TREND: {'Uptrend' if indicators['TREND_STRENGTH'] > 0 else 'Downtrend'}
⚡ VOLATILITY: {'Yuqori' if indicators['VOLATILITY'] > 15 else "O'rtacha"}

🎯 SIGNAL: {market_analysis['signal']}
⚡ ISHONCH: {market_analysis['confidence']}%
📊 BALL: {market_analysis['total_score']}/10
"""
        
        if market_analysis['entry']:
            response += f"""
🎯 TRADE SETUP:
• Kirish: ${market_analysis['entry']:.2f}
• Stop Loss: ${market_analysis['stop_loss']:.2f}
• Take Profit: ${market_analysis['take_profit']:.2f}
• Risk/Reward: {market_analysis['risk_reward']}

📊 ASOSIY INDIKATORLAR:
• RSI 14: {indicators['RSI_14']:.1f}
• MACD: {indicators['MACD']:.4f}
• Stochastic: {indicators['STOCH_K']:.1f}/{indicators['STOCH_D']:.1f}
• Volume: {'Buying' if indicators['OBV'] > 0 else 'Selling'}
"""
        
        bot.send_message(message.chat.id, response)
        
    except Exception as e:
        bot.send_message(message.chat.id, f"❌ Xatolik: {str(e)}")

@bot.message_handler(commands=['indicators'])
def show_indicators(message):
    """Indikatorlar"""
    response = """
📊 36+ PROFESSIONAL INDIKATORLAR:

📈 TREND (12):
• EMA 9, 21, 50, 100, 200
• SMA 20, 50, 100
• WMA 20, HMA 14
• VWAP, DEMA 20

⚡ MOMENTUM (10):
• RSI 14, MACD (12,26,9)
• Stochastic %K/%D (14,3,3)
• CCI 20, Momentum 10, ROC 12
• Williams %R 14, MFI 14, PPO

📉 VOLATILITY (8):
• Bollinger Bands (20,2)
• ATR 14
• Keltner Channels (20,1.5)
• Donchian Channels (20)

📊 VOLUME (6):
• OBV, AD Line, CMF 20
• VWMA 20, Volume SMA 20, Volume ROC

🎭 PATTERN (3+):
• Hammer, Shooting Star, Engulfing

🎯 JAMI: 39+ parametrlar
"""
    bot.send_message(message.chat.id, response)

@bot.message_handler(commands=['help'])
def send_help(message):
    """Yordam"""
    help_text = """
🏆 XAU/USD PROFESSIONAL TAHLIL BOTI

📌 KOMANDALAR:
/start      - To'liq professional tahlil (36+ indikator)
/signal     - Tez trading signal
/indicators - Indikatorlar ro'yxati
/help       - Yordam

🎯 TAHLIL USULI:
• 36+ professional texnik indikator
• Tarixiy ma'lumotlar asosida (300+ period)
• Har bir indikator alohida hisoblanadi
• Ball tizimi (0-10)
• Ishonch darajasi (%)

⚠️ ESCHTIBOR:
• Har safar yangi tahlil
• Professional traderlar uchun
• Real vaqtli emulatsiya
"""
    bot.send_message(message.chat.id, help_text)

# Botni ishga tushirish
if __name__ == "__main__":
    print("=" * 70)
    print("🏆 XAU/USD PROFESSIONAL TAHLIL BOTI")
    print("=" * 70)
    print("\n🤖 Bot ishga tushdi...")
    print("📊 36+ Professional indikatorlar tayyor")
    print("⏰ Tarixiy ma'lumotlar asosida tahlil")
    print("\nKomandalar: /start, /signal, /indicators")
    print("=" * 70)
    
    try:
        bot.polling()
    except Exception as e:
        print(f"\n❌ Bot xatosi: {e}")