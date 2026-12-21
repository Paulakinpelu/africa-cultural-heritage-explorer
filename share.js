// Share buttons for the Africa Cultural Heritage Explorer.
// Links are built from the current page URL at click time, so they always
// point at wherever the app is actually hosted (verified live URL).
(function () {
  var mount = document.getElementById('share-buttons');
  if (!mount) return;
  var url = window.location.href.split('#')[0];
  var title = document.title;
  var text = 'Explore 43 African cultures with machine learning — topic ' +
    'modelling, similarity networks and computer-vision sculpture matching:';
  var hashtags = '#AfricanHeritage #AfricaInDiaspora #AfricaCultura ' +
    '#AfricaUnion #UNO #DigitalHumanities #MachineLearning #ComputerVision';
  var allHashtags = hashtags + ' #AfricanUnion #UnitedNations #UNESCO ' +
    '#PanAfrican #AfricanDiaspora #CulturalHeritage #OpenScience ' +
    '#AfricanStudies #HeritageTech #AfricanArt #AfricanSculpture ' +
    '#TopicModelling #DeepLearning #MuseumTech #GLAM #AfricanCulture';
  var enc = encodeURIComponent;
  var links = [
    ['LinkedIn', 'https://www.linkedin.com/sharing/share-offsite/?url=' + enc(url)],
    ['X', 'https://twitter.com/intent/tweet?text=' + enc(text + ' ' + hashtags) +
      '&url=' + enc(url)],
    ['Facebook', 'https://www.facebook.com/sharer/sharer.php?u=' + enc(url)],
    ['Threads', 'https://www.threads.net/intent/post?text=' +
      enc(text + ' ' + url + ' ' + hashtags)],
    ['WhatsApp', 'https://wa.me/?text=' + enc(text + ' ' + url + ' ' + hashtags)],
    ['Telegram', 'https://t.me/share/url?url=' + enc(url) + '&text=' + enc(text + ' ' + hashtags)],
    ['Email', 'mailto:?subject=' + enc(title) + '&body=' + enc(text + '\n' + url)]
  ];
  mount.innerHTML = links.map(function (l) {
    return '<a class="share-btn" target="_blank" rel="noopener" ' +
      'aria-label="Share on ' + l[0] + '" href="' + l[1] + '">' + l[0] + '</a>';
  }).join(' ') +
    ' <button type="button" class="share-btn" id="copy-link">Copy link</button>' +
    ' <button type="button" class="share-btn" id="copy-tags">Copy hashtags</button>' +
    '<p class="src" id="share-status" role="status"></p>' +
    '<p class="src">' + allHashtags + '</p>';
  function copy(value, label) {
    var status = document.getElementById('share-status');
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(value).then(function () {
        status.textContent = label + ' copied.';
      }, function () { status.textContent = value; });
    } else {
      status.textContent = value;
    }
  }
  document.getElementById('copy-link').onclick = function () { copy(url, 'Link'); };
  document.getElementById('copy-tags').onclick = function () { copy(allHashtags, 'Hashtags'); };
})();
