from pathlib import Path
import pandas as pd
import streamlit as st

# Dashboard membaca hasil penelitian yang sudah dibuat oleh clustering.py.
BASE = Path(__file__).resolve().parent
HASIL = BASE / 'hasil_clustering'
FITUR = ['CC', 'MI', 'HV', 'HD', 'HE']
NAMA = {
    'CC': 'Cyclomatic Complexity', 'MI': 'Maintainability Index',
    'HV': 'Halstead Volume', 'HD': 'Halstead Difficulty',
    'HE': 'Halstead Effort',
}

st.set_page_config(page_title='Analisis Kualitas Kode Sumber', page_icon='📊', layout='wide')
st.markdown('''<style>
    [data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.25);
        border-radius: 12px; padding: 15px;}
    [data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.2);}
</style>''', unsafe_allow_html=True)


def baca_csv(nama, kolom, lokasi=HASIL):
    path = lokasi / nama
    try:
        data = pd.read_csv(path)
    except (OSError, ValueError) as e:
        st.error(f'Tidak dapat membaca {path.name}: {e}')
        st.info('Pastikan dashboard.py berada di folder PENELITIAN_SKRIPSI dan jalankan python clustering.py terlebih dahulu.')
        st.stop()
    if not set(kolom).issubset(data.columns) or data.empty:
        st.error(f'Isi {nama} tidak lengkap atau kosong.')
        st.stop()
    return data


def tabel(data, nama):
    st.dataframe(data, use_container_width=True, hide_index=True)
    st.download_button('Unduh CSV', data.to_csv(index=False).encode('utf-8-sig'),
                       file_name=nama, mime='text/csv', key=nama)


def gambar(nama, caption):
    path = HASIL / nama
    if path.is_file():
        st.image(str(path), caption=caption, use_container_width=True)
        st.download_button('Unduh grafik PNG', path.read_bytes(), file_name=nama,
                           mime='image/png', key=nama)
    else:
        st.warning(f'Grafik {nama} belum ditemukan. Jalankan python clustering.py.')


df = baca_csv('hasil_kmeans.csv', ['Repository', 'Cluster'] + FITUR)
evaluasi = baca_csv('evaluasi_cluster.csv', ['K', 'WCSS', 'Silhouette'])
profil = baca_csv('profil_cluster.csv', ['Cluster', 'Jumlah_repository'] + FITUR)
jumlah = len(df)
k = df['Cluster'].nunique()
baris_k = evaluasi.loc[evaluasi['K'] == k]
if baris_k.empty or baris_k['Silhouette'].isna().any():
    st.error('Evaluasi untuk jumlah cluster pada hasil K-Means tidak ditemukan.')
    st.stop()
skor = float(baris_k['Silhouette'].iloc[0])
wcss = float(baris_k['WCSS'].iloc[0])
valid = evaluasi.dropna(subset=['Silhouette'])
terbaik = valid.loc[valid['Silhouette'].idxmax()]
jumlah_cluster = df.groupby('Cluster').size()

with st.sidebar:
    st.title('📊 Code Quality')
    st.caption('Dashboard penelitian | K-Means')
    menu = st.radio('Menu penelitian', ['Ringkasan', 'Dataset', 'Software Metrics',
                     'Elbow Method', 'Silhouette Score', 'Hasil Clustering', 'Metodologi'])
    st.divider()
    st.write(f'**Objek:** {jumlah} repository Python')
    st.write('**Tools:** Radon 6.0.1, Python, Scikit-learn')
    if jumlah < 30:
        st.caption('Pengujian awal untuk bimbingan. Target proposal: 30 repository.')
    if st.button('Muat ulang hasil'):
        st.rerun()

st.title('Analisis dan Klasterisasi Kualitas Kode Sumber Open Source')
st.caption('Cyclomatic Complexity · Maintainability Index · Halstead Metrics · K-Means')
if jumlah < 30:
    st.info('Status: pengujian awal untuk bimbingan dosen. Hasil belum merupakan kesimpulan final skripsi.')

if menu == 'Ringkasan':
    a, b, c, d = st.columns(4)
    a.metric('Repository', jumlah)
    b.metric('Fitur metrik', len(FITUR))
    c.metric('Jumlah cluster', k)
    d.metric('Silhouette Score', f'{skor:.6f}')
    st.caption(f'WCSS pada K={k}: {wcss:.6f}. Silhouette Score bukan persentase akurasi.')
    kiri, kanan = st.columns(2)
    with kiri:
        st.subheader('Distribusi cluster')
        distribusi = jumlah_cluster.rename('Jumlah repository').reset_index()
        distribusi['Cluster'] = distribusi['Cluster'].map(lambda x: f'Cluster {x}')
        st.bar_chart(distribusi.set_index('Cluster'))
    with kanan:
        st.subheader('Elbow Method')
        st.line_chart(evaluasi.set_index('K')[['WCSS']])
    st.subheader('Profil rata-rata cluster')
    st.dataframe(profil.round(4), hide_index=True, use_container_width=True)
    st.caption('Interpretasi cluster berdasarkan perbandingan metrik, bukan label mutu absolut.')
    st.warning('Pada ekstraksi awal, beberapa file tutorial dan pendukung masih ikut dianalisis. Ruang lingkup kode produksi perlu diseragamkan sebelum penelitian final.')

elif menu == 'Dataset':
    st.header('Dataset penelitian')
    tab1, tab2, tab3 = st.tabs(['Data awal', 'Data bersih', 'Normalisasi'])
    with tab1:
        awal = baca_csv('dataset_metrics.csv', ['Repository'] + FITUR, BASE)
        a, b, c = st.columns(3)
        a.metric('Jumlah baris', len(awal))
        b.metric('Sel kosong', int(awal.isna().sum().sum()))
        c.metric('Baris duplikat', int(awal.duplicated().sum()))
        tabel(awal, 'dataset_metrics.csv')
        log = BASE / 'log_error.csv'
        if log.exists():
            try:
                error = pd.read_csv(log)
                st.write(f'File gagal dianalisis (menurut log): {len(error)}')
                if not error.empty:
                    st.dataframe(error, hide_index=True)
            except (OSError, ValueError):
                st.warning('Log error tidak dapat dibaca.')
    with tab2:
        bersih = baca_csv('dataset_bersih.csv', ['Repository'] + FITUR)
        tabel(bersih, 'dataset_bersih.csv')
    with tab3:
        normal = baca_csv('dataset_normalisasi.csv', ['Repository'] + FITUR)
        st.write('Hasil StandardScaler: fitur ditransformasikan ke skala yang sebanding.')
        tabel(normal, 'dataset_normalisasi.csv')

elif menu == 'Software Metrics':
    st.header('Perbandingan Software Metrics')
    metrik = st.selectbox('Pilih metrik', FITUR, format_func=lambda x: f'{x} — {NAMA[x]}')
    st.write('Nilai MI yang lebih tinggi mengindikasikan estimasi kemudahan pemeliharaan yang lebih baik. Metrik lain menggambarkan kompleksitas atau ukuran/usaha kode.')
    urut = df[['Repository', metrik]].sort_values(metrik, ascending=False)
    st.bar_chart(urut.set_index('Repository'))
    st.dataframe(urut.round(4), hide_index=True, use_container_width=True)
    st.subheader('Statistik deskriptif')
    st.dataframe(df[FITUR].describe().round(4), use_container_width=True)

elif menu == 'Elbow Method':
    st.header('Evaluasi Elbow Method')
    st.write('WCSS mengukur jumlah kuadrat jarak anggota cluster terhadap centroid. Nilainya cenderung turun ketika jumlah cluster bertambah.')
    gambar('elbow_method.png', 'Grafik WCSS terhadap jumlah cluster')
    st.metric(f'WCSS pada K={k}', f'{wcss:.6f}')
    st.dataframe(evaluasi[['K', 'WCSS']].round(6), hide_index=True, use_container_width=True)
    st.caption('Titik siku ditafsirkan bersama Silhouette Score, bukan hanya dari penurunan WCSS terbesar.')

elif menu == 'Silhouette Score':
    st.header('Evaluasi Silhouette Score')
    a, b = st.columns(2)
    a.metric('K dengan skor tertinggi', int(terbaik['K']))
    b.metric('Silhouette tertinggi', f"{terbaik['Silhouette']:.6f}")
    gambar('silhouette_score.png', 'Perbandingan Silhouette Score untuk setiap K')
    tabel(evaluasi, 'evaluasi_cluster.csv')
    st.caption('Skor berada pada rentang -1 sampai 1. K=1 tidak memiliki Silhouette Score.')

elif menu == 'Hasil Clustering':
    st.header('Hasil pengelompokan repository')
    pilihan = st.multiselect('Filter cluster', sorted(df['Cluster'].unique().tolist()),
                             default=sorted(df['Cluster'].unique().tolist()),
                             format_func=lambda x: f'Cluster {x}')
    subset = df[df['Cluster'].isin(pilihan)]
    st.write(f'Menampilkan {len(subset)} dari {jumlah} repository.')
    tabel(subset, 'hasil_kmeans.csv')
    st.subheader('Profil setiap cluster (skala asli)')
    tabel(profil, 'profil_cluster.csv')
    st.subheader('Visualisasi PCA — seluruh repository')
    gambar('visualisasi_pca.png', 'PCA dua dimensi untuk visualisasi hasil K-Means')
    st.caption('PCA digunakan untuk visualisasi; K-Means dijalankan pada lima fitur yang telah dinormalisasi.')

else:
    st.header('Metodologi penelitian')
    st.markdown('''
1. Mengumpulkan repository Python open source dari GitHub.
2. Mengekstrak CC, MI, HV, HD, dan HE dengan Radon 6.0.1.
3. Menyusun dataset per repository serta memeriksa data kosong dan duplikasi.
4. Melakukan normalisasi menggunakan StandardScaler.
5. Menguji kandidat K menggunakan Elbow Method dan Silhouette Score.
6. Mengelompokkan repository menggunakan K-Means.
7. Menginterpretasi profil cluster dan memvisualisasikan hasil dengan PCA.
    ''')
    st.write('**Parameter program clustering:** random_state=42, n_init=20 (sesuai clustering.py yang digunakan).')
    st.write('**Unit analisis:** satu repository per baris. CC dirata-ratakan dari blok fungsi/metode yang dikumpulkan program ekstraksi; MI dan Halstead dirata-ratakan per file.')
    st.write('**Batasan:** dashboard menampilkan hasil yang tersimpan, bukan mengeksekusi ulang Radon atau K-Means. Hasil awal belum mengukur seluruh aspek kualitas perangkat lunak.')

st.divider()
st.caption('Penelitian Teknik Informatika | Analisis Kualitas Kode Sumber Open Source')
