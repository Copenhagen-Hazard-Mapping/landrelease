<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<!-- landrelease heat map: area-budget class of one surface's own ranking. Classes 1-4 on the
     ColorBrewer YlOrRd ramp (colour-blind safe), darkest for the top 1 % of area; class 5 is
     fully transparent so the basemap shows through. A class is a share of area by model rank,
     not a probability and not a survey outcome. -->
<qgis version="3.34.0" styleCategories="AllStyleCategories">
  <pipe>
    <provider>
      <resampling enabled="false" zoomedInResamplingMethod="nearestNeighbour" zoomedOutResamplingMethod="nearestNeighbour" maxOversampling="2"/>
    </provider>
    <rasterrenderer type="paletted" band="1" opacity="1" alphaBand="-1" nodataColor="">
      <rasterTransparency/>
      <minMaxOrigin>
        <limits>None</limits>
        <extent>WholeRaster</extent>
        <statAccuracy>Estimated</statAccuracy>
        <cumulativeCutLower>0.02</cumulativeCutLower>
        <cumulativeCutUpper>0.98</cumulativeCutUpper>
        <stdDevFactor>2</stdDevFactor>
      </minMaxOrigin>
      <colorPalette>
        <paletteEntry value="1" color="#bd0026" alpha="255" label="top 1 % of area by model rank"/>
        <paletteEntry value="2" color="#f03b20" alpha="255" label="1-2 %"/>
        <paletteEntry value="3" color="#fd8d3c" alpha="255" label="2-5 %"/>
        <paletteEntry value="4" color="#fecc5c" alpha="255" label="5-10 %"/>
        <paletteEntry value="5" color="#ffffb2" alpha="0" label="rest"/>
      </colorPalette>
    </rasterrenderer>
    <brightnesscontrast brightness="0" contrast="0" gamma="1"/>
    <huesaturation saturation="0" grayscaleMode="0" colorizeOn="0" colorizeRed="255" colorizeGreen="128" colorizeBlue="128" colorizeStrength="100" invertColors="0"/>
    <rasterresampler maxOversampling="2"/>
    <resamplingStage>resamplingFilter</resamplingStage>
  </pipe>
  <blendMode>0</blendMode>
</qgis>
