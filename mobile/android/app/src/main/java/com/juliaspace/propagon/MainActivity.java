package com.juliaspace.propagon;

import android.os.Bundle;
import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        // the light or dark background of the app while the page loads, in place of a white flash
        getBridge().getWebView().setBackgroundColor(getColor(R.color.app_background));
    }
}
