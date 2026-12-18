"""カメラと繰り返し再生する動画のフレーム取得。"""

import cv2


def read_frame(cap, is_file):
    """動画の末尾では一度だけ巻き戻す。シーク成功後も読めなければ終了する。"""
    try:
        ok, frame = cap.read()
        if not ok and is_file and cap.set(cv2.CAP_PROP_POS_FRAMES, 0):
            ok, frame = cap.read()
    except cv2.error as exc:
        print("画像の読み取りに失敗しました: %s" % exc)
        return False, None
    if not ok:
        print("動画を再読み込みできないため終了します。" if is_file else "カメラから画像を取得できません。")
    return ok, frame
